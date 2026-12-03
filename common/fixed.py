import numpy as np
import cv2
from pathlib import Path
from collections import Counter
from pipeline import maps, save, distance, ab, raster, rules
from experiment import load
from PIL import Image


def fixed(prefix):
    hospital = prefix == "h"
    path = (
        "inputs/scan.png"
        if hospital
        else "c.png"
    )
    gray = np.asarray(Image.open(path).convert("L"))
    lines = load(prefix + "-lines.json")
    truth = load(prefix + "-labels.json")
    if hospital:
        lines = {k: r["global"] for k, r in lines.items()}
        stage = Path("inputs/preprocess")
        hints = maps(
            *(
                np.load(stage / k / "hospital.npy")
                for k in ["boundary_pred", "refined_heuristic"]
            ),
            gray.shape,
        )
        distances = dict(zip(["early", "final"], map(distance, hints[:2])))
    else:
        lines = {r["id"]: r["line"] for r in lines}
        truth = {r["id"]: r["truth"] for r in truth}
        distances = {}
    out = Path("results") / ("hospital" if hospital else "10624")
    out.mkdir(exist_ok=True)
    rows = {}
    for mode, img in [
        ("original", gray),
        (
            "adaptive",
            cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 7
            ),
        ),
    ]:
        rows[mode] = {}
        for k, line in lines.items():
            f = rules.predict(img, line)
            r = dict(
                truth=truth[k],
                pair=f["pair"],
                geometry=f["class"] == "wall",
                kind=f["class"],
            )
            for source, d in distances.items():
                r[source] = r["geometry"] or (
                    f["class"] == "unknown"
                    and float((ab.pixels(d, raster.sample(np.array(line))) <= 7).mean())
                    >= 0.6
                )
            rows[mode][k] = r
        for key in ["pair", "geometry", *distances]:
            print(
                prefix,
                mode,
                key,
                Counter(r["truth"] for r in rows[mode].values() if r[key]),
            )
    save(out / "fixed.json", rows)


if __name__ == "__main__":
    for key in "hc":
        fixed(key)
