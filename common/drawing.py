"""Optional visual trace. Long connected ink is not a semantic wall label."""

import numpy as np
import cv2
from pathlib import Path
from skimage.morphology import skeletonize
from pipeline import read, render
from cp22_centerlines import paths


def simplify(ink):
    edges = []
    for chain in paths(skeletonize(ink)):
        pts = cv2.approxPolyDP(chain.astype(np.float32), 1.25, False).reshape(-1, 2)
        edges.extend(zip(pts, pts[1:]))
    return edges


def drawing(gray, out):
    ink = (gray < 180).astype("uint8")
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    # Thin parallel diagonals with at least two nearby repetitions.
    thin = ink & (1 - thick)
    hatch = np.zeros_like(ink)
    for kernel in [np.eye(13, dtype="uint8"), np.fliplr(np.eye(13, dtype="uint8"))]:
        diagonals = cv2.morphologyEx(
            cv2.dilate(thin, np.ones((1, 3), "uint8")), cv2.MORPH_OPEN, kernel
        )
        for trans in (False, True):
            d = diagonals.T if trans else diagonals
            starts = (d > 0) & (np.roll(d, 1, axis=1) == 0)
            count = cv2.boxFilter(starts.astype("uint8"), -1, (71, 1), normalize=False)
            hit = d * (count >= 3)
            hatch |= hit.T if trans else hit
    ink[thin.astype(bool) & (cv2.dilate(hatch, np.ones((9, 9), "uint8")) > 0)] = 0
    _, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
    keep = stats[:, 2:4].max(axis=1) >= 80
    keep[0] = False
    lines = simplify(keep[ids])
    return render(out / "drawing.svg", gray.shape, [("drawing", "#123d56", lines)])[
        "drawing"
    ]


if __name__ == "__main__":
    out = Path("results/hospital")
    drawing(read(out / "scan.png"), out)
