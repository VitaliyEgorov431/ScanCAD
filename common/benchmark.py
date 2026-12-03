"""Compare the solid-band profile on all registered floor-1 plans, without tuning."""

import numpy as np
import cv2
import sys
from pathlib import Path
from pipeline import save, read, render, mask, distance
from experiment import load
from replay import gold
import solid


def main(root):
    reg = load(root / "registration.json")
    output = Path("results/benchmark")
    output.mkdir(exist_ok=True, parents=True)
    rows = {}
    for key, info in reg.items():
        if info["method"] != "official_identity" or info["quality"] != "pass":
            continue
        folder = root / "input" / key
        gray = read(folder / "scan.png")
        g, roi, _ = gold(str(folder / "model"), gray.shape)
        dg = distance(g)
        rows[key] = {}
        for mode, img in [
            ("native", gray),
            (
                "adaptive",
                cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 7
                ),
            ),
        ]:
            lines, _ = solid.filled(img)
            v = render(
                output / (key + "-" + mode + ".svg"),
                img.shape,
                [("walls", "#123d56", lines)],
            )
            p = mask(gray.shape, v["walls"])
            dp = distance(p)
            rows[key][mode] = dict(
                gold=int(g[roi].sum()),
                covered=int(((dp <= 3) & roi & (g > 0)).sum()),
                pred=int(p[roi].sum()),
                correct=int(((dg <= 3) & roi & (p > 0)).sum()),
            )
        print(key, rows[key], flush=True)
    save(output / "scores.json", rows)
    for mode in ("native", "adaptive"):
        vals = [r[mode] for r in rows.values()]
        s = {k: sum(v[k] for v in vals) for k in vals[0]}
        print(
            mode,
            s,
            "pooled",
            s["covered"] / s["gold"],
            s["correct"] / s["pred"],
            "median coverage",
            np.median([v["covered"] / v["gold"] for v in vals]),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
