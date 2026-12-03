"""Vectorize a native scan with optional cached Blueprint hints."""

import argparse
import numpy as np
import json
from pathlib import Path
from pipeline import analyze, assemble, read, render, proposals, maps
import solid
from fusion import fuse
from drawing import simplify, drawing


def strokes(gray, out):
    render(
        out / "strokes.svg",
        gray.shape,
        [("unclassified", "#334155", simplify(gray < 180))],
    )
    drawing(gray, out)


def vectorize(gray, out, hints=None, tolerance=3, manual=None):
    if hints is None:
        hints = [np.zeros_like(gray)] * 3
    assert all(m.shape == gray.shape for m in hints)
    base, f, aux = analyze(gray, out)
    results = assemble(gray, base, f, hints, out, manual, tolerance)
    proposals(base, aux, out)
    strokes(gray, out)
    results.update(solid.run(gray, out, manual))
    results.update(fuse(gray.shape, out, results))
    return results, base


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", type=Path)
    p.add_argument("output", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--hints",
        type=Path,
        help="NPZ with native-grid early, final and classes arrays",
    )
    source.add_argument(
        "--blueprint",
        type=Path,
        help="Blueprint data/preprocess folder for this scan stem",
    )
    p.add_argument("--tolerance", type=float, default=3)
    p.add_argument("--manual", type=Path, help="JSON array of [kind,[x0,y0,x1,y1]]")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    gray = read(a.scan)
    hints = None
    if a.hints:
        with np.load(a.hints) as z:
            hints = [z[k] for k in ("early", "final", "classes")]
    elif a.blueprint:
        hints = maps(
            *(
                np.load(a.blueprint / k / (a.scan.stem + ".npy"))
                for k in ["boundary_pred", "refined_heuristic"]
            ),
            gray.shape,
        )
    vectorize(
        gray,
        a.output,
        hints,
        a.tolerance,
        json.loads(a.manual.read_bytes()) if a.manual else None,
    )
