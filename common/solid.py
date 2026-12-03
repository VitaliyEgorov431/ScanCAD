import numpy as np
import cv2
from pathlib import Path
from pipeline import save, read, render, mask, clip, interval, rules
from experiment import load, labels, score


def filled(gray):
    ink = (gray < 205).astype("uint8")
    # Keep wide bands; thin dimension lines must not connect components.
    wide = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(wide)
    keep = (stats[:, 4] >= 100) & (stats[:, 2:4].max(axis=1) >= 16)
    keep[0] = False
    wide = keep[ids].astype("uint8")
    edges = []
    for c in cv2.findContours(wide, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        pts = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
        if len(pts) >= 3:
            edges.extend(zip(pts, np.roll(pts, -1, axis=0)))
    return np.array(edges, float).reshape(-1, 2, 2), wide


def gaps(gray, wide):
    found = []
    for tr in [False, True]:
        ink = gray.T if tr else gray
        m = wide.T if tr else wide
        groups = {}
        for y, row in enumerate(m):
            runs = rules.runs(row)
            for (a, b), (c, d) in zip(runs, runs[1:]):
                if b - a >= 9 and d - c >= 9 and 26 <= c - b <= 160:
                    groups.setdefault((b, c), []).append(y)
        for (b, c), ys in groups.items():
            for rr in np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1):
                y, Y = rr[0], rr[-1] + 1
                if not 7 <= Y - y <= min(48, (c - b) * 0.7):
                    continue
                # Adjacent bands must end here, not extend across the gap.
                if m[max(y - 3, 0) : Y + 3, b + 3 : c - 3].mean() > 0.08:
                    continue
                strokes = (ink[y:Y, b + 3 : c - 3] < 205).mean(axis=1) > 0.8
                kind = "window" if len(rules.runs(strokes)) >= 2 else "gap"
                found.append((kind, [y, b, Y, c] if tr else [b, y, c, Y]))
    return found


def run(gray, out, known=None):
    edges, wide = filled(gray)
    auto = gaps(gray, wide)
    save(out / "gaps.json", auto)
    result = {}
    for name, boxes in [("auto", auto), ("known", known)]:
        if boxes is None:
            continue
        walls = (
            [s for line in edges for s in clip(line, boxes)]
            if name == "known"
            else edges
        )
        layers = [("walls", "#123d56", walls)]
        for k, col in [("door", "#d35a0a"), ("gap", "#d35a0a"), ("window", "#008f99")]:
            layers.append((k, col, [interval(b) for t, b in boxes if t == k]))
        result["solid-" + name] = render(
            out / ("solid-" + name + ".svg"), gray.shape, layers
        )["walls"]
    return result


def test_car():
    for wing in ["lower", "right"]:
        out = Path("results") / wing
        rr = load(out / "reference.json")
        gray = read(out / "scan.png")
        g = read(out / "gold.png") > 0
        known = [(k, [a + 256 for a in b]) for k, b in labels(rr)]
        results = run(gray, out, known)
        scores = {
            k: score(mask(gray.shape, v)[256:-256, 256:-256], g, rr)
            for k, v in results.items()
        }
        print(wing, scores["solid-auto"])
        save(out / "solid-scores.json", scores)


if __name__ == "__main__":
    test_car()
