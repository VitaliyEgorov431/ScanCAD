import numpy as np
import cv2
import json
from pathlib import Path
from pipeline import analyze, assemble, maps, save, read, mask, distance, proposals


def load(p):
    return json.loads(Path(p).read_bytes())


def car_maps(shape):
    root = Path("inputs")
    d = root / "inputs/src2"
    cl = read(d / "export/car-classes.png")
    edge = read(d / "export/car-WALL.png")
    early = np.full(cl.shape, np.nan)
    for key, v in load(d / "manifest.json").items():
        if v["source"] != "car":
            continue
        tile = np.load(
            root
            / "restart/arms/src2/repo/data/preprocess/boundary_pred"
            / (key + ".npy")
        )
        a, b, c, e = np.array(v["core"]) * 2
        x, y = v["x"] * 2, v["y"] * 2
        assert np.isnan(early[b:e, a:c]).all()
        early[b:e, a:c] = tile[b - y : e - y, a - x : c - x]
    assert np.isfinite(early).all()
    return maps(early, cl, shape, edge)


def labels(rr):
    boxes = [("window", b) for b in rr["windows"]]
    # Fixed guard on either side of an annotated door centreline.
    for x, y, X, Y in rr["door_spans"]:
        assert Y == y
        boxes.append(("door", [x, y - 12, X, Y + 12]))
    return boxes


def score(p, g, rr):
    roi = np.zeros_like(g, bool)
    roi[12:-12, 12:-12] = True
    res = {}
    for tol in [3, 2 * 5600 / 1024]:
        recall = (distance(p)[roi & (g > 0)] <= tol).mean()
        off = int(((distance(g) > tol) & roi & (p > 0)).sum())
        total = int(p[roi].sum())
        res[str(tol)] = dict(
            coverage=round(100 * recall, 2),
            off_px=off,
            total_px=total,
            precision=round(100 * (1 - off / total), 2) if total else None,
        )
    res["opening_occupancy"] = []
    for kind, (x, y, X, Y) in labels(rr):
        vertical = kind == "window"
        inside = (
            p[y + 5 : Y - 5, x : X + 1] if vertical else p[y : Y + 1, x + 5 : X - 5]
        )
        res["opening_occupancy"].append(
            round(float(inside.any(axis=int(vertical)).mean()), 3)
        )
    res["negative_px"] = sum(
        int(p[y:Y, x:X].sum()) for x, y, X, Y in rr["negative_boxes"]
    )
    return res


def car():
    gray = read("car.png")
    assert gray.shape == (3956, 5600)
    hints = car_maps(gray.shape)
    for wing in ("lower", "right"):
        rr = load("reference.json")[wing]
        x, y = rr["origin"]
        w, h = rr["size"]
        pad = 256
        crop = np.s_[y - pad : y + h + pad, x - pad : x + w + pad]
        core = np.s_[pad : pad + h, pad : pad + w]
        tile = gray[crop]
        out = Path("results") / wing
        base, f, aux = analyze(tile, out)
        localmaps = [m[crop] for m in hints]
        known = [(k, [a + pad for a in b]) for k, b in labels(rr)]
        results = assemble(tile, base, f, localmaps, out, known)
        proposals(base, aux, out)
        solid = np.zeros((h, w), np.uint8)
        for a, b, c, e in rr["wall_rects"]:
            solid[b:e, a:c] = 1
        g = solid - cv2.erode(solid, np.ones((3, 3), np.uint8))
        results["all-lines"] = base
        scores = {}
        cv2.imwrite(str(out / "scan.png"), tile)
        cv2.imwrite(str(out / "gold.png"), g * 255)
        for key, lines in results.items():
            scores[key] = score(mask(tile.shape, lines)[core], g, rr)
        scores["blueprint-only"] = score(localmaps[1][core], g, rr)
        save(out / "scores.json", scores)
        save(out / "reference.json", rr)
        print(wing, {k: v["3"] for k, v in scores.items()})


if __name__ == "__main__":
    car()
