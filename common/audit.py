import numpy as np
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter
from pipeline import save, mask, distance, clip, interval, ab, raster, multi
from experiment import load


def lines(path, kind=None):
    return np.array(
        [
            [float(e.get(k)) for k in ("x1", "y1", "x2", "y2")]
            for g in ET.parse(path).getroot()
            if kind is None or g.get("id") == kind
            for e in g
        ]
    ).reshape(-1, 2, 2)


def hospital_check():
    out = Path("results/hospital")
    truth = load("h-labels.json")
    samples = load("h-lines.json")
    summary = {}
    for key in [
        "drawing",
        "strokes",
        "early-auto",
        "geometry-auto",
        "final-auto",
        "solid-auto",
        "hybrid",
        "guarded",
        "proposals",
    ]:
        group = (
            "walls" if key.endswith("-auto") else "base" if key == "proposals" else None
        )
        path = out / (key + ".svg")
        edges = (
            np.concatenate([lines(path, k) for k in ["solid", "added"]])
            if key == "hybrid"
            else lines(path, "walls" if key == "guarded" else group)
        )
        d = distance(mask((5500, 3600), edges))
        cover = {
            i: float((ab.pixels(d, raster.sample(np.array(r["global"]))) <= 3).mean())
            for i, r in samples.items()
        }
        counts = Counter(truth[i] for i, v in cover.items() if v >= 0.8)
        print(key, counts)
        summary[key] = dict(counts=counts, coverage=cover)
    save(out / "svg-check.json", summary)


def car_check():
    for wing in ["lower", "right"]:
        out = Path("results") / wing
        rr = load(out / "reference.json")
        known = load(out / "manual.json")
        w, h = rr["size"]
        result = {}
        for algo in ["auto", "gaps"]:
            pred = load(out / (algo + ".json"))
            rows = []
            for kind, box in known:
                a, b = np.array(interval(box))
                matches = []
                for i, (typ, B) in enumerate(pred):
                    if typ != kind and not (
                        kind == "door" and typ in ["portal", "gap"]
                    ):
                        continue
                    p, q = np.array(interval(B))
                    if max(np.linalg.norm(a - p), np.linalg.norm(b - q)) <= 12:
                        matches.append(i)
                rows.append(matches)
            used = set(i for row in rows for i in row)
            unmatched = []
            for i, (_, box) in enumerate(pred):
                x, y = np.mean(interval(box), axis=0) - 256
                if 12 <= x < w - 12 and 12 <= y < h - 12 and i not in used:
                    unmatched.append(i)
            result[algo] = dict(matches=rows, unmatched_centers=unmatched)
        print(wing, result)
        save(out / "opening-check.json", result)


def invariants():
    line = np.array([[0.0, 0], [100.0, 0]])
    boxes = [("door", [20, -2, 40, 2]), ("door", [35, -2, 60, 2])]
    assert np.array_equal(clip(line, boxes), [[[0, 0], [20, 0]], [[60, 0], [100, 0]]])
    assert np.array_equal(clip(line, [("window", [48, -30, 52, 30])]), [line])
    for out in Path("results").iterdir():
        if not (out / "graph.json").exists():
            continue
        g = load(out / "graph.json")
        v, m = multi.apply_edits(np.array(g["raw"]), g["edits"])
        assert not multi.broken_joins(np.array(g["raw"]), m)
        assert np.array_equal(v, g["base"])
        points = {tuple(row[4]) for row in g["edits"]}
        survival = {}
        for name in (
            "geometry-auto",
            "final-auto",
            "early-unprotected",
            "early-auto",
            "guarded",
        ):
            endpoints = Counter(
                map(tuple, lines(out / (name + ".svg"), "walls").reshape(-1, 2))
            )
            survival[name] = sum(endpoints[t] >= 3 for t in points)
        save(
            out / "junctions.json",
            dict(
                unique_contacts=len(points),
                shared_ends_broken_by_edit=0,
                degree_at_least_three=survival,
            ),
        )
        print(out, "edits", len(g["edits"]))
    for path in Path("results").rglob("*.svg"):
        xy = lines(path)
        assert np.isfinite(xy).all()
        assert np.all(np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1) > 0), path


if __name__ == "__main__":
    hospital_check()
    car_check()
    invariants()
