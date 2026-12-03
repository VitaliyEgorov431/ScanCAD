"""Experimental union. Keep source layers separately for review."""

from pathlib import Path
import numpy as np
from pipeline import ab, raster, mask, distance, render, clip, interval, read, save
from experiment import load, score


def fuse(shape, out, results):
    solid = results["solid-auto"]
    early = results["early-auto"]
    boxes = load(out / "gaps.json")
    windows = []
    for kind, (x, y, X, Y) in boxes:
        if kind != "window":
            continue
        windows.append((kind, [x - 3, y - 3, X + 3, Y + 3]))
    guarded = [p for line in early for p in clip(line, windows)]
    d = distance(mask(shape, solid))
    extra = [s for s in guarded if (ab.pixels(d, raster.sample(s)) > 3).mean() >= 0.8]
    marks = [("window", "#008f99", [interval(b) for k, b in boxes if k == "window"])]
    accepted = render(
        out / "guarded.svg", shape, [("walls", "#123d56", guarded), *marks]
    )
    groups = render(
        out / "hybrid.svg",
        shape,
        [("solid", "#123d56", solid), ("added", "#b34d30", extra), *marks],
    )
    return {
        "guarded": accepted["walls"],
        "hybrid": np.concatenate((groups["solid"], groups["added"])),
    }


if __name__ == "__main__":
    from audit import lines

    for name in ("hospital", "lower", "right"):
        out = Path("results") / name
        gray = read(out / "scan.png")
        res = fuse(
            gray.shape,
            out,
            {
                k: lines(out / (k + ".svg"), "walls")
                for k in ["solid-auto", "early-auto"]
            },
        )
        if name != "hospital":
            rr = load(out / "reference.json")
            g = read(out / "gold.png") > 0
            values = {
                k: score(mask(gray.shape, v)[256:-256, 256:-256], g, rr)
                for k, v in res.items()
            }
            save(out / "fusion-scores.json", values)
            print(name, values)
