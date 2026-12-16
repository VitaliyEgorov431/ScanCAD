"""CONTOUR-02 joint rendering and assignment, with optional PyTorch refinement."""

import json
from collections import defaultdict

import cv2
import ezdxf
import numpy as np
from geometry import angle, lines, norm, pts, read_scene, rot, uv, valid
from proposals import propose
from scipy.optimize import Bounds, LinearConstraint, least_squares, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from shapely import LineString, Point, Polygon
from shapely.ops import unary_union


def profiles(arr, image, device):
    if device == "fast" or not arr:
        for a in arr:
            a["gpu"] = a["fit"]
        return
    import torch

    tensor = torch.tensor(1 - image / 255.0, device=device, dtype=torch.float32)[
        None, None
    ]
    g = defaultdict(list)
    for i, a in enumerate(arr):
        g[len(a["fit"])].append(i)
    for k, ids in g.items():
        b = torch.tensor(
            [arr[i]["fit"] for i in ids], device=device, dtype=torch.float32
        )
        # fixed pixel probes across sides, differentiable local antialiased stroke at the trial position
        u = torch.nn.functional.normalize(b.roll(-1, 1) - b, dim=-1)
        normal = torch.stack([-u[:, :, 1], u[:, :, 0]], dim=-1)
        a = torch.linspace(0.06, 0.94, 24, device=device)[None, None, :, None]
        m = b[:, :, None] * (1 - a) + b.roll(-1, 1)[:, :, None] * a
        r = torch.linspace(-3, 3, 13, device=device)
        pts = m[:, :, :, None] + normal[:, :, None, None] * r[:, None]
        grid = (
            pts / torch.tensor([tensor.size(3), tensor.size(2)], device=device) * 2 - 1
        )
        target = torch.nn.functional.grid_sample(
            tensor, grid.reshape(1, -1, 13, 2), align_corners=False
        ).reshape(len(ids), k, 24, 13)
        delta = torch.zeros_like(b, requires_grad=True)
        w = torch.ones_like(b[:, :, 0], requires_grad=True)
        opt = torch.optim.Adam([delta, w], lr=0.09)
        for step in range(24):
            opt.zero_grad()
            z = b + delta
            e = torch.nn.functional.normalize(z.roll(-1, 1) - z, dim=-1)
            v = torch.stack([-e[:, :, 1], e[:, :, 0]], dim=-1)
            off = ((pts - z[:, :, None, None]) * v[:, :, None, None]).sum(-1)
            pred = torch.sigmoid(5 * (w[:, :, None, None] - off.abs()))
            loss = (
                torch.sqrt((target - pred) ** 2 + 0.02).mean()
                + 0.015 * delta.square().mean()
                + 0.01 * (w - 1).square().mean()
            )
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-1.5, 1.5)
                w.clamp_(0.45, 2.4)
        for i, q in zip(ids, z.detach().cpu().numpy()):
            arr[i]["gpu"] = q.round(4).tolist()


def reconstruct(file, im, dest, Y, device, workers=0):
    def xy(c):
        return np.array([c[0], Y - c[1]])

    P, ids, aux = read_scene(file, Y)
    if len(P) < 3:
        import shutil

        shutil.copyfile(file, dest / "contours.dxf")
        return
    L, U = uv(P)
    m = P.mean(1)
    dark = cv2.dilate(np.uint8(im < 212), np.ones((3, 3), np.uint8))
    if device != "fast":
        import torch
    pool = propose(im, P, workers)
    profiles(pool, im, device)

    def solve(p, g, loss):
        uv(lines(p))[1]
        reg = abs(angle(p)) < 0.055

        def fun(x):
            x = x.reshape(-1, 2)
            return np.r_[(x - p).ravel(), (x - g).ravel() * 0.85, angle(x)[reg] * 22]

        return least_squares(
            fun, p.ravel(), max_nfev=6, loss=loss, f_scale=0.45
        ).x.reshape(-1, 2)

    def rect(p):
        q = cv2.boxPoints(cv2.minAreaRect(np.float32(p))).astype(float)
        return min(
            [np.roll(z, i, axis=0) for z in [q, q[::-1]] for i in range(4)],
            key=lambda z: norm(p - z).sum(),
        )

    def calc(p):
        # local samples of raster support on and beside each side
        q = np.roll(p, -1, axis=0)
        u = uv(lines(p))[1]
        v = np.stack([-u[:, 1], u[:, 0]], 1)
        z = p[:, None] + (q - p)[:, None] * np.linspace(0.025, 0.975, 48)[None, :, None]
        xy = z[:, :, None] + v[:, None, None] * np.arange(-3, 4)[:, None]
        r = (
            1
            - cv2.remap(
                im,
                np.float32(xy.reshape(-1, 7, 2) - 0.5),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )
            / 255.0
        )
        pred = np.array([0, 0, 0.4, 1, 0.4, 0, 0])
        return float(np.mean(abs(r - pred)))

    def verify(p):
        for a, b in lines(p):
            z = np.linspace(a, b, max(8, int(norm(b - a) * 1.5))).astype(int)
            if (
                z.min() < 0
                or z[:, 0].max() >= im.shape[1]
                or z[:, 1].max() >= im.shape[0]
            ):
                return False
            ok = dark[z[:, 1], z[:, 0]]
            if ok.mean() < 0.985 or np.diff(np.flatnonzero(np.r_[1, ok, 1])).max() > 3:
                return False
        return True

    full = np.vstack([P, aux])
    tree = cKDTree(full.reshape(-1, 2))
    from functools import lru_cache

    @lru_cache(None)
    def attached(i):
        p = P[i]
        v = rot(U[i])
        j = np.array(tree.query_ball_point(m[i], L[i] / 2 + 2))
        dv = full.reshape(-1, 2)[j] - p[0]
        t = dv @ U[i]
        return j[(abs(dv @ v) < 0.65) & (t > -0.45) & (t < L[i] + 0.45)]

    def parts(q, g):
        res = []
        whole = 0
        err = []
        for h, (a, b) in zip(g, lines(q)):
            x, y = P[h]
            a, b = sorted([a, b], key=lambda p: (p - x) @ U[h])
            t = (a - x) @ U[h]
            v = (y - b) @ U[h]
            if min(t, v) < -5.5 or max(abs((np.array([a, b]) - x) @ rot(U[h]))) > 1.3:
                return None
            if max(t, v) < 2.5:
                whole += 1
            for d1, d2, k in [(x, a, t), (b, y, v)]:
                if k > 2.5:
                    res.append((h, d1, d2))
                else:
                    err.append(norm(d1 - d2))
        if whole < len(q) - 2 or len(res) > 2:
            return None
        return res, max(err, default=0)

    def continuity(q, g, res):
        border = unary_union(
            [Polygon(q).boundary] + [LineString([a, b]) for i, a, b in res]
        )
        return all(
            border.distance(Point(full.reshape(-1, 2)[j])) < 1.1
            for i in g
            for j in attached(i)
            if j // 2 not in g
        )

    # pin coincident vertices
    def pinned(q, g):
        return np.array(
            [
                min(norm(P[h] - a).min() for h in (g[i - 1], g[i])) < 0.13
                for i, a in enumerate(q)
            ]
        )

    def prepare(d):
        p = np.array(d["fit"])
        g = d["members"]
        r = parts(p, g)
        if r is None or d["coverage"] < 0.76:
            return
        s, e = r
        d["base"] = True
        d["cost"] = calc(p)
        if not verify(p) or not continuity(p, g, s):
            return
        mask = pinned(p, g)
        opts = {"fit": p, "gpu": np.array(d["gpu"])}
        if len(p) < 10:
            opts["regular"] = solve(p, opts["gpu"], "huber")
        if d["kind"] == "rectangle":
            a = rect(p)
            if norm(a - p).max() < 1.4:
                opts["rect"] = a
        scores = {}
        for k, q in opts.items():
            q[mask] = p[mask]
            res = parts(q, g)
            if (
                res is None
                or not valid(q)
                or not verify(q)
                or not continuity(q, g, res[0])
            ):
                continue
            scores[k] = calc(q) + 0.014 * norm(q - p).mean()
        if not scores:
            # All variants failed validation. Keep the input lines unchanged.
            d["rejected"] = "no_valid_variant"
            return
        d["q"] = pts(opts[min(scores, key=scores.get)])
        d["err"] = float(e)
        d["splits"] = len(s)
        d["scores"] = scores

    for d in pool:
        prepare(d)
    good = [i for i, d in enumerate(pool) if "q" in d]

    refpoly = [
        np.array([xy(v) for v in e.get_points("xy")])
        for e in ezdxf.readfile(file).modelspace().query("LWPOLYLINE")
        if e.closed and len(e) >= 3
    ]

    def shape(p):
        return np.sort(norm(p - np.roll(p, 1, axis=0)))

    def repeats(p):
        return sum(
            len(x) == len(p) and norm(shape(x) - shape(p)) < 2.5 for x in refpoly
        )

    for i in good:
        d = pool[i]
        d["repeat"] = int(repeats(np.array(d["q"])))

    # Areas with overlapping polygons may coexist only if source prims are distinct
    def choose():
        valid0 = good
        if not valid0:
            return []
        vals = []
        r = []
        c = []
        for j, i in enumerate(valid0):
            d = pool[i]
            g = d["members"]
            score = (
                len(g) * 0.42
                + 1.6 * d["coverage"]
                - 0.63 * d["splits"]
                - 0.2 * d["err"]
                - d["cost"] * 2
                + 0.07 * len(d["source"])
            )
            score += 0.4 * (d["kind"] == "rectangle")
            score += 0.28 * min(3, d["repeat"])
            vals.append(score)
            for h in g:
                r.append(h)
                c.append(j)
        a = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(P), len(vals))).tocsr()
        x = milp(
            -np.array(vals),
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, 0, 1),
        )
        if not x.success:
            raise RuntimeError(x.message)
        return [valid0[j] for j in np.flatnonzero(x.x > 0.5)]

    draw = full
    low = draw.min(1)
    high = draw.max(1)

    def raster(corner, size, ls, k):
        out = np.zeros((size * k, size * k), np.uint8)
        if len(ls):
            cv2.polylines(
                out,
                list(np.int32(np.rint((ls - corner) * k - 0.5))),
                False,
                255,
                max(1, int(1.35 * k)),
                cv2.LINE_AA,
            )
        return (
            cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA).astype(float)
            / 255.0
        )

    def linemesh(q, extra):
        return np.vstack([lines(q)] + [[[a, b]] for h, a, b in extra])

    def optimize(i, sz=256):
        h = pool[i]
        g = h["members"]
        p = np.array(h["q"])
        box = np.ptp(p, 0)
        sz = max(sz, min(1024, int(max(box) + 20)))
        sz = min(sz, min(im.shape))
        corner = np.int32(
            np.clip((p.min(0) + p.max(0) - sz) / 2, 0, np.array(im.shape[::-1]) - sz)
        )
        x, y = corner
        visible = ((high >= corner - 4) & (low <= corner + sz + 4)).all(1)
        visible[g] = False
        bg = draw[visible]
        orig = P[g]
        res, _ = parts(p, g)
        obs = 1 - im[y : y + sz, x : x + sz] / 255.0
        context = raster(corner, sz, bg, 2)
        mask = raster(corner, sz, linemesh(p, res), 1)
        yy, xx = np.nonzero(cv2.dilate(np.uint8(mask > 0.1), np.ones((7, 7), np.uint8)))
        if not len(xx):
            return
        if len(xx) > 5000:
            ind = np.linspace(0, len(xx) - 1, 5000).astype(int)
            xx = xx[ind]
            yy = yy[ind]
        if device == "fast":
            origerr = raster(corner, sz, bg, 2)

            def score(mesh):
                return float(
                    (
                        (np.maximum(origerr, raster(corner, sz, mesh, 2)) - obs) ** 2
                    ).sum()
                )

            h["scene"] = pts(p)
            h["accept"] = score(linemesh(p, res)) <= score(orig) + 0.6
            return

        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        z = tensor(np.stack([xx + x + 0.5, yy + y + 0.5], 1))
        img0 = tensor(obs[yy, xx])
        back = tensor(context[yy, xx])
        aa = tensor(p)
        delta = torch.zeros_like(aa, requires_grad=True)
        th = torch.tensor(0.69, device=device, requires_grad=True)
        pin = tensor(~pinned(p, g))[:, None]
        opt = torch.optim.Adam([delta, th], 0.065)
        for _ in range(14):
            opt.zero_grad()
            q = aa + delta * pin
            e = q.roll(-1, 0) - q
            t = (((z[:, None] - q) * e).sum(2) / (e.square().sum(1) + 1e-5)).clamp(0, 1)
            dist = ((z[:, None] - q - t[:, :, None] * e).square().sum(2) + 1e-5).sqrt()
            val = torch.sigmoid((th - dist) * 4.3)
            pred = 1 - (1 - back) * (1 - val).prod(1)
            loss = (
                (pred - img0).square() + 0.003
            ).sqrt().mean() + 0.04 * delta.square().mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-0.85, 0.85)
                th.clamp_(0.35, 1.8)
        q = q.detach().cpu().numpy().astype(float)
        optp = parts(q, g)
        if (
            optp is None
            or not valid(q)
            or not verify(q)
            or not continuity(q, g, optp[0])
        ):
            q = p
            optp = parts(q, g)
        variants = [orig, linemesh(p, res), linemesh(q, optp[0])]
        scores = []
        for k in [1, 2, 4]:
            back0 = raster(corner, sz, bg, k)
            scores.append(
                [
                    round(
                        float(
                            (
                                (np.maximum(back0, raster(corner, sz, t, k)) - obs) ** 2
                            ).sum()
                        ),
                        4,
                    )
                    for t in variants
                ]
            )
        scores = np.array(scores)
        gain = scores[:, 0, None] - scores[:, 1:]
        pick = int(np.argmax(np.median(gain, axis=0)))
        h["window"] = int(sz)
        h["score"] = scores.tolist()
        h["scene"] = pts(q if pick else p)
        h["accept"] = bool(
            np.median(gain[:, pick]) >= -0.6 and gain[:, pick].min() > -6
        )

    selected = choose()
    for i in selected:
        optimize(i)
    accepted = [i for i in selected if pool[i].get("accept")]

    def apply(diag=False):
        doc = ezdxf.readfile(file)
        ms = doc.modelspace()
        doc.layers.new("C02_CONTOUR", dxfattribs={"color": 5})
        if diag:
            doc.layers.new("C02_ORIGINAL", dxfattribs={"color": 1}).off()
        out = []
        for i in accepted:
            d = pool[i]
            g = d["members"]
            p = np.array(d["scene"])
            r, err = parts(p, g)
            for h, a, b in r:
                ms.add_line(
                    xy(a), xy(b), dxfattribs={"layer": doc.entitydb[ids[h]].dxf.layer}
                )
            for h in g:
                e = doc.entitydb[ids[h]]
                if diag:
                    e.dxf.layer = "C02_ORIGINAL"
                else:
                    ms.delete_entity(e)
            ent = ms.add_lwpolyline(
                [xy(a) for a in p], close=True, dxfattribs={"layer": "C02_CONTOUR"}
            )
            out.append([ent.dxf.handle, i, [ids[j] for j in g]])
        if not diag:
            (dest / "trace.json").write_text(json.dumps(out))
        tag = "diagnostic" if diag else "contours"
        doc.saveas(dest / (tag + ".dxf"))
        check = ezdxf.readfile(dest / (tag + ".dxf"))
        a = check.audit()
        if a.errors or a.fixes:
            raise ValueError("Invalid contour export")
        for h, i, _ in out:
            if not check.entitydb[h].closed:
                raise ValueError("Open contour after export")

    apply(True)
    apply()
    (dest / "candidates.json").write_text(json.dumps(pool), encoding="utf-8")
