"""Classify fixed stroke geometry from its raster context. No labels enter predict()."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from PIL import Image, ImageDraw

TASK = Path(__file__).resolve().parent
OLD = TASK / "output/cp47-wall-review"
OUT = TASK / "output/cp47-wall-rules"
SCAN = TASK / "output/holdout-st-elizabeths/central-wing.png"
SRC_DXF = TASK / "output/cp46-hospital/results/hospital-candidates.dxf"
R = 112
PAD = 120
LAYERS = {
    "wall": "PROBABLE_WALL",
    "unknown": "UNCLASSIFIED_STROKE",
    "hatch": "POSSIBLE_HATCH",
    "dimension": "POSSIBLE_DIMENSION",
}


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def frame(gray, line):
    a, b = np.asarray(line, float)
    delta = b - a
    axis = delta / np.linalg.norm(delta)
    if axis[np.argmax(np.abs(axis))] < 0:
        a, axis = b, -axis
    length = round(np.linalg.norm(delta))
    t = np.arange(-PAD, length + PAD + 1)[None, :]
    s = np.arange(-R, R + 1)[:, None]
    px = (a[0] + t * axis[0] - s * axis[1]).astype("float32")
    py = (a[1] + t * axis[1] + s * axis[0]).astype("float32")
    patch = cv2.remap(
        gray, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )
    # Rotating a one-pixel diagonal spreads its ink between two samples.
    threshold = 192 if np.min(np.abs(axis)) > 1e-6 else 128
    return patch < threshold, length, abs(np.degrees(np.arctan2(axis[1], axis[0]))) % 90


def regular(values, min_span):
    # Sequences must be consecutive; skipping irregular strokes can mimic hatching.
    d = np.diff(values)
    for i, step in enumerate(d):
        if not 4 <= step <= 30:
            continue
        j = i + 1
        while j < len(d) and 4 <= d[j] <= 30 and abs(d[j] - step) <= 0.25 * step:
            j += 1
        if j - i >= 3 and values[j] - values[i] >= min_span:
            yield values[i : j + 1]


def ink_width(mask, length):
    widths = []
    for x in np.linspace(PAD + 2, PAD + length - 2, 23).astype(int):
        for lo, hi in runs(mask[:, x]):
            if lo <= R < hi and hi - lo <= 18:
                widths.append(hi - lo)
                break
    return float(np.clip(np.median(widths) if widths else 1, 1, 12))


def line_run(row, length):
    def overlap(lohi):
        lo, hi = lohi
        return max(0, min(hi, PAD + length + 1) - max(lo, PAD))

    parts = runs(row)
    return max(parts, key=overlap) if parts else (0, 0)


def turn(mask, main_run, other_run, other_y, width):
    gap = abs(other_y - R)
    depth = max(12, int(2 * width), int(np.ceil(0.65 * gap)))
    wiggle = max(1, int(np.ceil(width / 2)))
    for side in (0, 1):
        x1, x2 = main_run[side] - side, other_run[side] - side
        if min(x1, x2) < 2 or max(x1, x2) >= mask.shape[1] - 2:
            continue
        if abs(abs(x1 - x2) - gap) > max(3, width, 0.25 * gap):
            continue

        def perpendicular(x, y, sign):
            ys = y + sign * np.arange(wiggle + 1, depth + wiggle + 1)
            if ys.min() < 0 or ys.max() >= mask.shape[0]:
                return False
            return any(
                mask[ys, xx].mean() >= 0.8
                for xx in range(
                    max(0, x - wiggle - 1), min(mask.shape[1], x + wiggle + 2)
                )
            )

        for direction in (-1, 1):
            if (
                perpendicular(x1, R, direction)
                and perpendicular(x2, other_y, direction)
                and not (
                    perpendicular(x1, R, -direction)
                    and perpendicular(x2, other_y, -direction)
                )
            ):
                return True
    return False


def hatched_band(mask, y2, width, lo, hi):
    margin = max(2, int(np.ceil(0.5 * width)) + 1)
    a, b = sorted((R, y2))
    lo, hi = int(lo), int(hi)
    if hi - lo < 18 or b - a < 2 * margin + 3:
        return False
    rows = {}

    def centers(y):
        if y not in rows:
            rows[y] = np.array(
                [(p + q - 1) / 2 for p, q in runs(mask[y, lo:hi]) if 1 <= q - p <= 4]
            )
        return rows[y]

    for y in range(a + margin, b - margin - 2):
        other = centers(y + 3)
        if len(other) < 4:
            continue
        for seq in regular(centers(y), max(12, 0.35 * (hi - lo))):
            distances = np.abs(seq[:, None] - other[None, :])
            if (distances.min(axis=1) <= 1).mean() >= 0.5:
                continue
            for dx in (-6, -4, -3, -2, 2, 3, 4, 6):
                if abs(dx) >= 0.5 * np.median(np.diff(seq)):
                    continue
                near = np.abs(seq[:, None] + dx - other[None, :]).min(axis=1) <= 1
                if near.mean() >= 0.85:
                    return True
    return False


def shape_mask(mask):
    y, x = np.nonzero(mask)
    src = mask[y.min() : y.max() + 1, x.min() : x.max() + 1].astype(np.uint8)
    h, w = src.shape
    s = 24 / max(h, w)
    dst = cv2.resize(
        src,
        (max(1, round(w * s)), max(1, round(h * s))),
        interpolation=cv2.INTER_NEAREST,
    )
    out = np.zeros((28, 28), bool)
    h, w = dst.shape
    y0, x0 = (28 - h) // 2, (28 - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = dst
    return out


@lru_cache(maxsize=1)
def digit_templates():
    templates = []
    for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
        for thickness in (1, 2):
            for n in range(10):
                img = np.zeros((50, 45), np.uint8)
                cv2.putText(
                    img, str(n), (5, 38), font, 1.15, 255, thickness, cv2.LINE_8
                )
                templates.append(shape_mask(img > 0))
    return np.array(templates)


def digit_group(mask, length):
    margin = min(18, int(0.1 * length))
    xlo = PAD - margin
    for lo, hi in ((R - 48, R - 2), (R + 3, R + 49)):
        sub = mask[lo:hi, xlo : PAD + length + margin + 1]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            sub.astype(np.uint8), connectivity=8
        )
        digits = []
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if x == 0 or y == 0 or x + w == sub.shape[1] or y + h == sub.shape[0]:
                continue
            if not (
                6 <= h <= 34 and 0.12 <= w / h <= 1.05 and 0.09 <= area / (w * h) <= 0.9
            ):
                continue
            glyph = shape_mask(labels[y : y + h, x : x + w] == i)
            tmp = digit_templates()
            score = max(
                ((tmp & g).sum((1, 2)) / (tmp | g).sum((1, 2))).max()
                for g in (glyph, glyph[::-1, ::-1])
            )
            if score >= 0.54:
                digits.append((x, y, w, h))
        for x, y, w, h in digits:
            for xx, yy, _, hh in digits:
                if (
                    0 <= xx - (x + w) <= 0.8 * max(h, hh)
                    and abs((y + h) - (yy + hh)) <= 0.3 * max(h, hh)
                    and 0.65 <= h / hh <= 1.55
                ):
                    return True
    return False


def dimension(mask, length, width):
    if width > 3 or length < 35:
        return False
    ends = []
    for target in (PAD, PAD + length):
        found = False
        for x in range(
            target - min(15, round(0.16 * length)),
            target + min(15, round(0.16 * length)) + 1,
        ):
            for slope in (-1, 0, 1):
                ds = np.array([-5, -4, -3, -2, 2, 3, 4, 5])
                hit = mask[R + ds, x + slope * ds]
                if hit[:4].mean() >= 0.75 and hit[4:].mean() >= 0.75:
                    found = True
                    break
            if found:
                break
        ends.append(found)
    return all(ends) and digit_group(mask, length)


def predict(gray, line):
    mask, L, angle = frame(gray, line)
    w = ink_width(mask, L)
    area = mask[:, PAD : PAD + L + 1]
    # Permit 1 px of local sampling tolerance and bridge up to two missed columns.
    sweep = cv2.dilate(mask.astype("uint8"), np.ones((3, 1), np.uint8))
    closed = cv2.morphologyEx(sweep, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8)).astype(
        bool
    )
    main = line_run(closed[R], L)
    support = sweep[:, PAD : PAD + L + 1].mean(axis=1)
    eligible = support >= 0.65
    gap0 = max(3, int(np.ceil(1.5 * w)))
    gap1 = min(100, max(24, int(16 * w)))
    offsets = np.abs(np.arange(len(eligible)) - R)
    eligible &= (offsets >= gap0) & (offsets <= gap1)
    pairs = []
    for u, v in runs(eligible):
        direct = area[u:v].mean(axis=1)
        ys = np.flatnonzero(direct == direct.max()) + u
        y = int(ys[len(ys) // 2])
        if direct.max() < 0.5:
            continue
        run = line_run(closed[y], L)
        lo = max(main[0], run[0], PAD)
        hi = min(main[1], run[1], PAD + L + 1)
        if hi - lo < 0.5 * (L + 1):
            continue
        y0, y1 = sorted((R, y))
        if not (~mask[y0 + 1 : y1, PAD : PAD + L + 1]).any(axis=0).mean() >= 0.65:
            continue
        pairs.append(
            {
                "offset": y - R,
                "span": [int(lo - PAD), int(hi - PAD)],
                "support": float(support[y]),
                "turn": bool(turn(mask, main, run, y, w)),
                "hatched_band": bool(hatched_band(mask, y, w, lo, hi)),
                "thickness": int(v - u),
            }
        )
    tilt = 20 <= angle <= 70
    hatch = False
    if w <= 3 and tilt:
        for seq in regular(
            np.array(sorted([0] + [p["offset"] for p in pairs if p["thickness"] <= 5])),
            12,
        ):
            shared = [p["span"] for p in pairs if p["offset"] in seq]
            if (
                0 in seq
                and shared
                and min(h for _, h in shared) - max(l for l, _ in shared) >= 0.5 * L
            ):
                hatch = True
                break
    dim = dimension(mask, L, w)
    has_turn = any(p["turn"] for p in pairs)
    has_band = any(p["hatched_band"] for p in pairs)
    kind = (
        "hatch"
        if hatch
        else "dimension"
        if dim
        else "wall"
        if has_turn or has_band
        else "unknown"
    )
    return {
        "class": kind,
        "pair": bool(pairs),
        "turn": has_turn,
        "band": has_band,
        "hatch": hatch,
        "dimension": bool(dim),
        "pen_width": w,
        "pairs": pairs,
    }


def export():
    candidates = json.loads((OLD / "candidates.json").read_bytes())
    gray = np.array(Image.open(SCAN).convert("L"))
    predictions = {
        key: {**r, **predict(gray, r["global"])} for key, r in candidates.items()
    }
    OUT.mkdir(exist_ok=True, parents=True)
    write(OUT / "predictions.json", predictions)
    doc = ezdxf.readfile(SRC_DXF)
    entities = list(doc.modelspace().query('LINE[layer=="RASTER_CANDIDATE"]'))
    assert len(entities) == len(candidates) == 54
    for layer, color in zip(LAYERS.values(), (3, 8, 5, 6), strict=True):
        if layer not in doc.layers:
            doc.layers.new(layer, dxfattribs={"color": color})
    for ent, r in zip(entities, predictions.values(), strict=True):
        np.testing.assert_array_equal(
            np.array([ent.dxf.start, ent.dxf.end])[:, :2] * [1, -1], r["global"]
        )
        ent.dxf.layer = LAYERS[r["class"]]
    doc.saveas(OUT / "hospital-wall-rules.dxf")
    new = ezdxf.readfile(OUT / "hospital-wall-rules.dxf")
    audit = new.audit()
    assert not audit.errors and not audit.fixes
    assert len(new.modelspace()) == len(doc.modelspace())
    for old, r in zip(entities, predictions.values(), strict=True):
        ent = new.entitydb[old.dxf.handle]
        np.testing.assert_array_equal(
            np.array([ent.dxf.start, ent.dxf.end])[:, :2] * [1, -1], r["global"]
        )
        assert ent.dxf.layer == LAYERS[r["class"]]


def assess():
    pred = json.loads((OUT / "predictions.json").read_bytes())
    labels = json.loads((OLD / "labels.json").read_bytes())
    assert pred.keys() == labels.keys()
    methods = {
        "all": lambda r: True,
        "pair": lambda r: r["pair"],
        "turn": lambda r: r["turn"],
        "band": lambda r: r["band"],
        "full": lambda r: r["class"] == "wall",
    }

    def metrics(objs, rule):
        yes = Counter(labels[k] for k, r in objs.items() if rule(r))
        n = Counter(labels[k] for k in objs)
        tp, fp = yes["wall"], sum(yes[k] for k in ("door", "text", "other"))
        return {
            "TP": tp,
            "FP": fp,
            "FN": n["wall"] - tp,
            "TN": sum(n[k] for k in ("door", "text", "other")) - fp,
            "unclear_as_wall": yes["unclear"],
            "as_wall": dict(yes),
            "reference": dict(n),
            "precision_known": tp / (tp + fp) if tp + fp else None,
            "recall_wall": tp / n["wall"] if n["wall"] else None,
        }

    out = {m: metrics(pred, fn) for m, fn in methods.items()}
    out["classes"] = dict(Counter(r["class"] for r in pred.values()))
    out["regions"] = {
        region: metrics(
            {k: r for k, r in pred.items() if r["region"] == region}, methods["full"]
        )
        for region in sorted({r["region"] for r in pred.values()})
    }
    out["confusion"] = {
        label: dict(Counter(r["class"] for k, r in pred.items() if labels[k] == label))
        for label in sorted(set(labels.values()))
    }
    write(OUT / "scores.json", out)
    full = Image.open(SCAN).convert("RGB")
    region_names = {
        "room": "Комната",
        "swing": "Двойная дверь",
        "corner": "Угол",
        "corridor": "Коридор",
    }
    names = {
        "wall": "стена",
        "door": "дверь",
        "text": "текст",
        "other": "прочее",
        "unclear": "спорно",
        "unknown": "не определён",
        "dimension": "вероятный размер",
        "hatch": "вероятная штриховка",
    }
    parts = [
        "<!doctype html><meta charset=utf-8><title>Стены CP-47</title><style>body{font:16px system-ui;max-width:880px;margin:2em auto}img{max-width:100%}td,th{padding:.35em;text-align:left}summary{cursor:pointer}</style>",
        "<h1>Проверка штрихов CP-47</h1><p>Метки на фрагментах: зелёные — подтверждённая стена, красные — ложная стена, синие — пропущенная стена, жёлтые — предложенная стена с неопределённым эталоном. Серые — остальные.</p>",
    ]
    for region in out["regions"]:
        group = {k: r for k, r in pred.items() if r["region"] == region}
        key, row = next(iter(group.items()))
        origin = np.asarray(row["global"])[0] - np.asarray(row["points"])[0]
        with Image.open(OLD / (key + ".png")) as card:
            w, h = (card.width - 8) // 2, card.height
        tile = full.crop((*origin, *(origin + [w, h])))
        overlay = tile.copy()
        draw = ImageDraw.Draw(overlay)
        for k, r in group.items():
            yes = r["class"] == "wall"
            color = (
                (
                    "#12825f"
                    if labels[k] == "wall"
                    else "#cc8b00"
                    if labels[k] == "unclear"
                    else "#cf3651"
                )
                if yes
                else ("#2966b0" if labels[k] == "wall" else "#93999b")
            )
            draw.line([tuple(p) for p in r["points"]], fill=color, width=3)
        result = Image.new("RGB", (2 * w + 8, h), "white")
        result.paste(tile, (0, 0))
        result.paste(overlay, (w + 8, 0))
        result.save(OUT / (region + ".png"))
        parts.append(
            f"<h2>{region_names[region]}</h2><img src='{region}.png' alt='Исходник и результат классификации'><details><summary>Все отрезки и признаки</summary><table><tr><th>Отрезок</th><th>Эталон</th><th>Правило</th><th>Пара / угол / штриховка внутри</th></tr>"
        )
        for k, r in group.items():
            flags = " / ".join("+" if r[x] else "−" for x in ("pair", "turn", "band"))
            parts.append(
                f"<tr><td><a href='../cp47-wall-review/{k}.png'>{k}</a></td><td>{names[labels[k]]}</td><td>{names[r['class']]}</td><td>{flags}</td></tr>"
            )
        parts.append("</table></details>")
    (OUT / "review.html").write_text("\n".join(parts), encoding="utf-8")
    print(
        {k: (out[k]["TP"], out[k]["FP"], out[k]["unclear_as_wall"]) for k in methods},
        out["classes"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("predict", "assess"))
    args = parser.parse_args()
    (export if args.step == "predict" else assess)()
