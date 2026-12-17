"""ScanCAD v8.0.2. All drawings, candidates and exports stay local."""

import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import cv2
import ezdxf
import ezdxf.zoom
import numpy as np
from export_text import check, export, libre, signature
from models import DEFAULT
from PIL import Image, ImageOps


def trace(im, out, y0):
    """Portable seed based on the skeleton chain extractor shipped with ScanCAD Plus."""
    from skimage.morphology import skeletonize

    # Spawned workers inherit sys.path. Adding plus/code there can shadow
    # engineering/geometry.py with the incompatible Plus module.
    path = Path(__file__).resolve().parents[1] / "plus" / "code" / "details.py"
    spec = importlib.util.spec_from_file_location("_scancad_plus_details", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the chain extractor from {path}")
    details = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(details)

    d = ezdxf.new("R2010")
    d.units = 0
    ms = d.modelspace()
    for chain in details.chains(skeletonize(im < 200)):
        p = cv2.approxPolyDP(chain, 1.0, False)[:, 0, :] + 0.5

        def pt(z):
            return (z[0], y0 - z[1])

        if len(p) >= 7 and np.linalg.norm(p[0] - p[-1]) < 2:
            c, r = cv2.minEnclosingCircle(np.float32(chain) + 0.5)
            if (
                r > 5
                and np.abs(np.linalg.norm(chain + 0.5 - c, axis=1) - r).max() < 1.45
            ):
                ms.add_circle(pt(c), r)
                continue
        for a, b in zip(p, p[1:]):
            if np.linalg.norm(a - b) >= 2:
                ms.add_line(pt(a), pt(b))
    if len(ms):
        ezdxf.zoom.extents(ms)
    d.saveas(out)


def raster(path):
    with Image.open(path) as f:
        rgba = ImageOps.exif_transpose(f).convert("RGBA")
        return np.array(
            Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert(
                "L"
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "output", type=Path, help="New directory, or new DXF for --librecad-only"
    )
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--seed", type=Path, help="Aligned pre-contour LINE drawing")
    g.add_argument(
        "--geometry", type=Path, help="Existing text-free Groups DXF, copied unchanged"
    )
    g.add_argument("--librecad-only", action="store_true")
    t = parser.add_mutually_exclusive_group()
    t.add_argument("--registry", type=Path, help="Rebuild from TEXT.jsonl")
    t.add_argument(
        "--prior",
        type=Path,
        help="Additional OCR candidates (JSON list with p, s, conf)",
    )
    t.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--models", type=Path, default=DEFAULT)
    parser.add_argument(
        "--device",
        choices=["fast", "cpu", "cuda"],
        default="fast",
        help="Contour refinement; cpu/cuda require torch",
    )
    parser.add_argument("--ocr-cuda", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Contour union processes (0: automatic, up to 10; 1: serial)",
    )
    parser.add_argument("--mask", type=Path, help="White text on black background")
    parser.add_argument(
        "--y-offset", type=float, help="DXF y = offset - pixel y. Default image height"
    )
    parser.add_argument(
        "--stamp",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="Top-left of lower right title block in pixels",
    )
    parser.add_argument("--scales", nargs="+", type=float, default=[1.0, 1.5, 2.0])
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    out = args.output
    if out.exists():
        parser.error("Output already exists")
    if args.librecad_only:
        if args.no_ocr or args.prior or args.registry or args.mask or args.stamp:
            parser.error("Use --librecad-only on its own")
        d = ezdxf.readfile(args.input)
        before = signature(d)
        libre(d)
        if out.suffix.lower() != ".dxf":
            parser.error("Expected .dxf output")
        out.parent.mkdir(parents=True, exist_ok=True)
        d.saveas(out)
        r = ezdxf.readfile(out)
        check(r)
        if signature(r) != before or [
            x.dxf.text for x in d.modelspace().query("TEXT")
        ] != [x.dxf.text for x in r.modelspace().query("TEXT")]:
            raise ValueError("Conversion mismatch")
        return
    if not all(0.25 <= s <= 3 for s in args.scales):
        parser.error("Use scales from 0.25 to 3")
    if not args.no_ocr and not args.registry:
        from models import FILES, verify

        for k, (_, _, sha) in FILES.items():
            verify(args.models / k, sha)
    im = raster(args.input)
    y0 = args.y_offset if args.y_offset is not None else len(im)
    if min(im.shape) < 32:
        parser.error("Image too small")
    digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    cv2.setNumThreads(1)
    out.mkdir(parents=True)
    geom = out / "GEOMETRY.dxf"
    if args.geometry:
        shutil.copyfile(args.geometry, geom)
    else:
        from contours import reconstruct
        from groups import group

        seed = args.seed
        if not seed:
            seed = out / "seed.dxf"
            trace(im, seed, y0)
        reconstruct(seed, im, out, y0, args.device, args.workers)
        group(out, y0)
        shutil.copyfile(out / "groups.dxf", geom)
    if args.no_ocr:
        check(ezdxf.readfile(geom))
        return
    if args.registry:
        arr = [
            json.loads(line)
            for line in args.registry.read_text("utf-8-sig").splitlines()
            if line.strip()
        ]
    else:
        from ocr import process

        arr = process(
            im,
            geom,
            y0,
            args.models,
            out,
            args.scales,
            args.ocr_cuda,
            raster(args.mask) if args.mask else None,
            args.stamp,
            args.prior,
        )
    if (out / "groups.json").is_file():
        groups = json.loads((out / "groups.json").read_text(encoding="utf8"))
        for item in arr:
            center = np.mean(item["p"], axis=0)
            item["group_links"] = [
                g["name"]
                for g in groups
                if (center >= g["box"][0]).all() and (center <= g["box"][1]).all()
            ]
    export(geom, out, arr, y0, digest)
    print("ScanCAD 8.0.2:", len(arr), "text objects")


if __name__ == "__main__":
    main()
