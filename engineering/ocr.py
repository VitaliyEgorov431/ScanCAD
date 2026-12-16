import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)


def std(s):
    return "".join(unicodedata.normalize("NFKC", s).upper().split())


def rect(p):
    return np.r_[np.min(p, 0), np.max(p, 0)]


def area(a):
    return np.maximum(a[..., 2:] - a[..., :2], 0).prod(-1)


def iou(a, b):
    z = np.maximum(
        np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0
    ).prod(-1)
    return z / np.maximum(1, area(a) + area(b) - z)


def cat(a, stamp):
    s = std(a["s"])
    x, y = np.mean(a["p"], 0)
    if stamp and x > stamp[0] and y > stamp[1]:
        return "STAMP"
    if re.fullmatch(r"[±+−-]?\d{1,4}[.,]\d{1,3}", s):
        return "LEVELS"
    if re.fullmatch(r"[Ø⌀]?\d{2,6}(ММ|М)?", s):
        return "DIMENSIONS"
    if (
        len(s) < 5
        or re.fullmatch(r"[A-ZА-Я0-9._/-]+", s)
        and any(t.isdigit() for t in s)
    ):
        return "LABELS"
    return "MAIN"


@lru_cache(None)
def font(s):
    for name in (
        s + ".ttf",
        {
            "DejaVuSans": "arial.ttf",
            "DejaVuSansCondensed": "arialn.ttf",
            "DejaVuSerif": "times.ttf",
        }[s],
    ):
        try:
            return ImageFont.truetype(name, 36)
        except OSError:
            pass
    return None


def render(s, img):
    best = 0
    face = "DejaVuSans"
    for name in ["DejaVuSans", "DejaVuSansCondensed", "DejaVuSerif"]:
        F = font(name)
        if F is None:
            continue
        b = F.getbbox(s)
        w, h = b[2] - b[0], b[3] - b[1]
        if w < 2 or h < 2:
            continue
        t = Image.new("L", (w, h))
        ImageDraw.Draw(t).text((-b[0], -b[1]), s, 255, font=F)
        a = (
            cv2.resize(
                np.array(t), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA
            ).astype(float)
            / 255
        )
        sc = 2 * (a * img).sum() / max(1, (a * a + img * img).sum())
        if sc > best:
            best = float(sc)
            face = name
    return best, face


def oriented(a):
    p = np.array(a["p"], float)
    if np.linalg.norm(p[2] - p[1]) > np.linalg.norm(p[1] - p[0]) * 1.35:
        p = np.roll(p, 1, axis=0)
    return p


def fuse(arr, im, circles, stamp):
    take = [
        o for o in arr if o["s"].strip() and o["conf"] >= 0.55 and len(o["s"]) < 200
    ]
    b = np.array([rect(o["p"]) for o in take])
    blocked = np.zeros(len(b), bool)
    out = []
    for i in sorted(
        range(len(b)),
        key=lambda j: (
            -(
                take[j]["conf"]
                + 0.016 * min(12, len(take[j]["s"]))
                + 0.05 * (take[j]["src"] == "legacy")
            )
        ),
    ):
        if blocked[i]:
            continue
        j = np.flatnonzero((iou(b, b[i]) >= 0.43) & ~blocked)
        if not len(j):
            continue
        blocked[j] = True
        group = [take[k] for k in j]
        votes = defaultdict(list)
        for a in group:
            votes[std(a["s"])].append(a)
        hyp = []
        for key, items in votes.items():
            r = max(items, key=lambda a: a["conf"] + 0.03 * (a["src"] == "legacy"))
            cnt = len(set(x["src"] for x in items))
            legacy = any(x["src"] == "legacy" for x in items)
            score = (
                r["conf"]
                + 0.043 * min(4, cnt - 1)
                + 0.018 * min(9, len(key))
                + 0.025 * legacy
            )
            if re.fullmatch(r"\d{3}[.,]\d{2}", key):
                score += 0.02
            if not any(t.isalnum() for t in key):
                score -= 0.15
            hyp.append(dict(r, score=score, votes=cnt))
        hyp.sort(key=lambda x: -x["score"])
        top = hyp[0]
        p = oriented(top)
        w, h = [max(2, np.linalg.norm(x)) for x in [p[1] - p[0], p[2] - p[1]]]
        W = int(max(10, min(550, 34 * w / h)))
        H = 34
        ar = cv2.warpPerspective(
            im,
            cv2.getPerspectiveTransform(
                np.float32(p), np.float32([[0, 0], [W, 0], [W, H], [0, H]])
            ),
            (W, H),
            borderValue=255,
        )
        ink = 1 - ar / 255.0
        xx, yy, ww, hh = cv2.boundingRect(np.uint8(ink > 0.38))
        if hh > 3 and ww > 2:
            ink = ink[yy : yy + hh, xx : xx + ww]
        for a in hyp[:3]:
            a["fit"], a["font"] = render(a["s"], ink)
        alt = max(hyp[:3], key=lambda a: a["score"] + 0.10 * a["fit"])
        a = dict(alt)
        a["category"] = cat(a, stamp)
        a["variants"] = [x["cid"] for x in group]
        a["alternatives"] = [
            dict(
                text=x["s"],
                support=x["votes"],
                score=round(x["score"], 4),
                fit=x.get("fit"),
            )
            for x in hyp
        ]
        a["variants_raw"] = [x["cid"] for x in group if x["src"].startswith("raw")]
        conflict = any(t.get("status") == "CONFLICT" for t in group)
        key = std(a["s"])
        c = oriented(a).mean(0)
        if key in ["O", "О", "Q", "0", "D", "О."] and any(
            np.linalg.norm(c - t[:2]) <= t[2] + 2 for t in circles
        ):
            conflict = True
        numerical = any(t.isdigit() for t in key)
        agree = (
            a["votes"] >= 2
            and len(key) > 1
            and a["conf"] >= 0.87
            and bool(a["variants_raw"])
        )
        if numerical and (
            a["votes"] < 3 or any(std(x["s"]) != key and x["conf"] > 0.85 for x in hyp)
        ):
            agree = False
        if len(hyp) > 1 and hyp[1]["score"] > hyp[0]["score"] - 0.06:
            agree = False
        if not any(t.isalnum() for t in key):
            agree = False
        a["status"] = "CONFLICT" if conflict else ("ACCEPT" if agree else "REVIEW")
        a["reason"] = (
            "geometry" if conflict else ("agreement" if agree else "uncertain")
        )
        out.append(a)
    return out


def level(s):
    return bool(re.fullmatch(r"\d{3}[.,]\d{2}", std(s)))


def rerank(arr, extra, cells, stamp):
    for i, a in enumerate(arr):
        a["before"] = a["s"]
        a["expand"] = extra.get(i, [])
        a["category"] = cat(a, stamp)
        key = std(a["s"])
        vs = [o for o in a["expand"] if o["conf"] > 0.8]
        alt = defaultdict(list)
        for b in vs:
            alt[std(b["s"])].append(b)
        for k, o in sorted(alt.items(), key=lambda x: -len(x[1])):
            if not k or k == key or a["status"] == "CONFLICT":
                continue
            b = max(o, key=lambda r: r["conf"])
            if (
                level(k)
                and not level(key)
                and (len(o) >= 2 or (key in k and len(key) > 2 and b["conf"] > 0.98))
            ):
                a.update(
                    s=b["s"],
                    src=b["src"],
                    conf=b["conf"],
                    status="REVIEW",
                    reason="expanded",
                    category="LEVELS",
                )
                break
            if (
                len(o) >= 2
                and len(key) >= 3
                and len(k) > len(key)
                and key in k
                and len(k) <= len(key) + 5
                and b["conf"] >= 0.91
                and not level(key)
            ):
                a.update(
                    s=b["s"],
                    src=b["src"],
                    conf=b["conf"],
                    status="REVIEW",
                    reason="expanded",
                )
                break
        if a["status"] == "ACCEPT":
            nums = lambda q: re.findall(r"[0-9.,+±−-]+", std(q))
            if any(nums(o["s"]) != nums(a["s"]) for o in vs) or (
                nums(a["s"]) and not any(std(o["s"]) == std(a["s"]) for o in vs)
            ):
                a.update(status="REVIEW", reason="number")
            elif (
                a["conf"] < 0.94
                or a["votes"] < 3
                or len(key) < 3
                or (len(vs) > 1 and not alt.get(key))
            ):
                a.update(status="REVIEW", reason="support")
    for i, o in enumerate(cells):
        s = std(o["s"])
        if len(s) < 2 or o["conf"] < 0.80:
            continue
        if not arr:
            arr.append(dict(o, category="TABLES", status="REVIEW", reason="cell"))
            continue
        b = rect(o["p"])
        a = np.array([rect(r["p"]) for r in arr])
        inter = np.maximum(
            0, np.minimum(a[:, 2:], b[2:]) - np.maximum(a[:, :2], b[:2])
        ).prod(1)
        j = np.argmax(iou(a, b))
        cls = cat(o, stamp)
        if iou(a[j], b) > 0.4:
            r = arr[j]
            r["cell"] = o
            if r["category"] == "MAIN":
                r["category"] = "TABLES"
            if std(r["s"]) != s and r["status"] == "ACCEPT":
                r.update(status="REVIEW", reason="cell")
            if (
                std(r["s"]) in s
                and len(s) > len(std(r["s"]))
                and o["conf"] > 0.92
                and r["status"] != "CONFLICT"
            ):
                r.update(
                    s=o["s"], src="cell", status="REVIEW", reason="cell", conf=o["conf"]
                )
        elif (inter / np.maximum(np.minimum(area(a), area(b)), 1)).max() < 0.25 and o[
            "conf"
        ] > 0.92:
            arr.append(
                dict(
                    o,
                    status="REVIEW",
                    reason="newcell",
                    category="STAMP" if cls == "STAMP" else "TABLES",
                    variants=[],
                    alternatives=[],
                    votes=1,
                )
            )
    for a in arr:
        a["status"] = a.get("status", "REVIEW")
        a["s"] = a["s"].replace("\n", " ").replace("\r", " ")
        if any(ch in a["s"] for ch in ["\\", "%"]) and a["status"] == "ACCEPT":
            a.update(status="REVIEW", reason="control")
    return arr


def cut(im, a):
    p = np.float32(a)
    w, h = [max(3, round(np.linalg.norm(d))) for d in [p[1] - p[0], p[2] - p[1]]]
    if w * h > 1500000:
        return np.ones((12, 12), np.uint8) * 255
    return cv2.warpPerspective(
        im,
        cv2.getPerspectiveTransform(p, np.float32([[0, 0], [w, 0], [w, h], [0, h]])),
        (w, h),
        borderValue=255,
    )


def read_cells(im, recognize):
    m = np.uint8(im < 180)
    gx = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, 57), np.uint8))
    gy = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((32, 1), np.uint8))
    cc = cv2.findContours(
        cv2.dilate(gx | gy, np.ones((3, 3), np.uint8)),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cand = []
    for i, c in enumerate(cc[0]):
        if cc[1][0, i, 3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (30 < w < 1000 and 16 < h < 130 and 0.86 * w * h < cv2.contourArea(c)):
            continue
        a = im[y + 2 : y + h - 2, x + 2 : x + w - 2]
        if not 0.015 < (a < 180).mean() < 0.48:
            continue
        cand.append((x, y, w, h))
    samples = []
    keys = []
    for x, y, w, h in cand:
        if sum(abs(Y - y) < 4 or abs(X - x) < 4 for X, Y, W, H in cand) < 3:
            continue
        a = im[y + 2 : y + h - 2, x + 2 : x + w - 2]
        X, Y, W, H = cv2.boundingRect(np.uint8(a < 185))
        if H < 7 or W < 5:
            continue
        xx = x + 2 + X
        yy = y + 2 + Y
        samples.append(
            cv2.copyMakeBorder(
                a[Y : Y + H, X : X + W], 3, 3, 4, 4, cv2.BORDER_CONSTANT, value=255
            )
        )
        keys.append([[xx, yy], [xx + W, yy], [xx + W, yy + H], [xx, yy + H]])
    ans = [
        dict(p=p, s=s, conf=v, src="cell")
        for p, (s, v) in zip(keys, recognize(samples))
    ]
    return ans


def expand(im, sam, arr, recognize):
    samples = []
    keys = []
    for i, a in enumerate(arr):
        p = oriented(a)
        p.mean(0)
        w, h = [np.linalg.norm(x) for x in [p[1] - p[0], p[2] - p[1]]]
        if min(w, h) < 4:
            continue
        t = (p[1] - p[0]) / w
        u = (p[3] - p[0]) / h
        for s, l, r, y, x in [
            ("wide", 0.37, 0.37, 0.03, im),
            ("left", 0.8, 0.08, -0.06, im),
            ("tight", -0.05, -0.05, -0.13, im),
            ("light", 0.55, 0.55, -0.03, sam),
        ]:
            if w > h * 6 and s in ["left", "light"]:
                continue
            q = (
                p
                + np.array([-l, r, r, -l])[:, None] * t * h
                + np.array([-y, -y, y, y])[:, None] * u * h
            )
            samples.append(cut(x, q))
            keys.append((i, s, q))
    ans = defaultdict(list)
    for (i, s, q), (t, v) in zip(keys, recognize(samples)):
        ans[i].append(dict(src=s, p=q.tolist(), s=t, conf=v))
    return ans


def process(
    im,
    geometry,
    y0,
    folder,
    dest,
    scales,
    cuda=False,
    mask=None,
    stamp=None,
    prior=None,
):
    import json

    import ezdxf
    from geometry import read_scene
    from paddle import create

    detect, recognize = create(folder, cuda)
    p, _, a = read_scene(geometry, y0)
    clean = im.copy()
    strokes = np.zeros_like(im)
    circles = []
    for x, y in np.vstack([p, a]):
        if np.linalg.norm(x - y) >= 42:
            cv2.line(strokes, tuple(np.int32(x)), tuple(np.int32(y)), 255, 2)
    clean[strokes > 0] = 255 - (255.0 - im[strokes > 0]) * 0.23

    def collect(e):
        if e.dxftype() == "CIRCLE":
            circles.append([e.dxf.center.x, y0 - e.dxf.center.y, e.dxf.radius])
        if e.dxftype() == "INSERT":
            for child in e.virtual_entities():
                collect(child)

    for e in ezdxf.readfile(geometry).modelspace():
        collect(e)
    attempts = []
    if prior:
        for i, item in enumerate(json.loads(prior.read_text(encoding="utf-8-sig"))):
            p = np.asarray(item["p"], dtype=float)
            if (
                p.shape != (4, 2)
                or not np.isfinite(p).all()
                or not 0 <= item["conf"] <= 1
            ):
                raise ValueError(f"Bad prior candidate {i}")
            attempts.append(dict(item, cid=f"legacy-{i}", src="legacy"))
    inputs = [("raw" + str(s), im, s) for s in scales] + [("clean", clean, 1)]
    sam = clean
    if mask is not None:
        if mask.shape != im.shape:
            raise ValueError("Text mask must match input size")
        sam = np.where(mask < 85, 255, im).astype("uint8")
        inputs.append(("mask", sam, 1))
    for name, image, scale in inputs:
        for i, o in enumerate(detect(image, scale)):
            attempts.append(dict(o, cid=name + "-" + str(i), src=name))
    # Try 90 and 270 degrees for ambiguous short boxes.
    crops = []
    sources = []
    for o in attempts:
        if not o["src"].startswith("raw"):
            continue
        p = oriented(o)
        img = cut(im, p)
        h, w = img.shape
        if 0.62 < w / h < 1.6:
            for k in [1, 3]:
                crops.append(np.rot90(img, k))
                sources.append(np.roll(p, -k, axis=0))
    for i, (p, (s, c)) in enumerate(zip(sources, recognize(crops))):
        attempts.append(
            dict(s=s, p=p.tolist(), conf=c, cid="rot-" + str(i), src="rotate")
        )
    (dest / "candidates.json").write_text(
        json.dumps(attempts, ensure_ascii=False), encoding="utf8"
    )
    arr = fuse(attempts, im, circles, stamp)
    cells = read_cells(im, recognize)
    (dest / "cells.json").write_text(
        json.dumps(cells, ensure_ascii=False), encoding="utf8"
    )
    return rerank(arr, expand(im, sam, arr, recognize), cells, stamp)
