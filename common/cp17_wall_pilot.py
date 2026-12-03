"""Compare line recovery on three native-resolution crops of the hotel scan."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import ezdxf
import numpy as np
from PIL import Image, ImageDraw

# Sheet pixel coordinates, selected and manually marked before running either method.
CROPS = {
    "long-wall": ((1920, 4690, 5250, 4800), [
        (2114, 4734, 5146, 4714),
    ]),
    "corner": ((2840, 4920, 3510, 5390), [
        (2885, 4953, 3483, 4949), (2904, 4971, 3315, 4969),
        (2885, 4953, 2886, 5368), (2904, 4971, 2904, 5368),
    ]),
    "door": ((7735, 1570, 8280, 1800), [
        (7781, 1689, 7899, 1688), (7999, 1687, 8266, 1685),
        (7781, 1705, 7899, 1704), (7999, 1703, 8266, 1701),
    ]),
}


def horizontal_runs(ink):
    peaks = cv2.HoughLines(ink, 1, np.pi / 3600, max(35, min(150, ink.shape[1] // 6)))
    slope = 0.0
    if peaks is not None:
        for _, angle in peaks[:, 0]:
            if abs(angle - np.pi / 2) <= np.deg2rad(2):
                slope = -1 / np.tan(angle)
                break
    matrix = np.float32([[1, 0, 0], [-slope, 1, 0]])
    rectified = cv2.warpAffine(ink, matrix, ink.shape[::-1], flags=cv2.INTER_NEAREST)
    supported = cv2.morphologyEx(rectified, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    supported = cv2.morphologyEx(supported, cv2.MORPH_OPEN, np.ones((1, 45), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(supported)
    for component, (x, y, width, height, _) in enumerate(stats[1:], 1):
        if height > 20 or width < 45:
            continue
        region = labels[y:y + height, x:x + width] == component
        ys, xs = np.nonzero(region & (rectified[y:y + height, x:x + width] != 0))
        if len(xs) < width:
            continue
        vx, vy, cx, cy = cv2.fitLine(np.column_stack((xs + x, ys + y)),
                                     cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        x0, x1 = x + int(xs.min()), x + int(xs.max())
        slope_fit = vy / vx
        yield [[x0, cy + (x0 - cx) * slope_fit + x0 * slope],
               [x1, cy + (x1 - cx) * slope_fit + x1 * slope]]


def fit_lines(gray):
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    horizontal = np.asarray(list(horizontal_runs(ink)), dtype=float).reshape(-1, 2, 2)
    vertical = np.asarray(list(horizontal_runs(ink.T)), dtype=float).reshape(-1, 2, 2)[:, :, ::-1]
    for h in horizontal:
        for v in vertical:
            dh, dv = h[1] - h[0], v[1] - v[0]
            along, _ = np.linalg.solve(np.column_stack((dh, -dv)), v[0] - h[0])
            joint = h[0] + along * dh
            hd = np.linalg.norm(h - joint, axis=1)
            vd = np.linalg.norm(v - joint, axis=1)
            if hd.min() <= 7 and vd.min() <= 7:
                h[hd.argmin()] = joint
                v[vd.argmin()] = joint
    return np.concatenate((horizontal, vertical))


def score(lines, references):
    remaining = set(range(len(lines)))
    matches = []
    for reference in references:
        if not remaining:
            matches.append(None)
            continue
        choices = [(float(error.max()), i, error.tolist())
                   for i in remaining for endpoints in (lines[i], lines[i, ::-1])
                   for error in [np.linalg.norm(endpoints - reference, axis=1)]]
        distance, index, errors = min(choices)
        if distance <= 8:
            remaining.remove(index)
            matches.append({"line": index, "endpoint_error_px": errors})
        else:
            matches.append(None)
    return matches


def export(out, name, samples):
    document = ezdxf.new("R2010")
    document.units = 0
    model = document.modelspace()
    expected = []
    for layer, lines in samples:
        document.layers.new(layer)
        for (x0, y0), (x1, y1) in lines:
            start, end = (x0, -y0, 0), (x1, -y1, 0)
            model.add_line(start, end, dxfattribs={"layer": layer})
            expected.append((layer, start, end))
    if expected:
        points = np.asarray([point for _, start, end in expected for point in (start, end)])
        low, high = points.min(axis=0), points.max(axis=0)
        document.set_modelspace_vport(height=1.1 * max(high - low), center=(high + low)[:2] / 2)
    path = out / f"{name}.dxf"
    document.saveas(path)
    readback = ezdxf.readfile(path)
    audit = readback.audit()
    entities = list(readback.modelspace())
    if audit.errors or audit.fixes or any(entity.dxftype() != "LINE" for entity in entities):
        raise ValueError(f"DXF audit failed: {path}")
    actual = [(e.dxf.layer, tuple(e.dxf.start), tuple(e.dxf.end)) for e in entities]
    if expected != actual:
        raise ValueError(f"DXF round-trip failed: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deep", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sets = {"pixel-fit": [], "reference": [], "deep": []}
    results = {}
    import pymupdf
    with pymupdf.open(args.source) as pdf:
        xref = pdf[0].get_images()[0][0]
        sheet = Image.open(BytesIO(pdf.extract_image(xref)["image"])).convert("L")
    for name, (box, endpoints) in CROPS.items():
        origin = np.asarray(box[:2])
        crop = sheet.crop(box)
        crop.save(args.output / f"{name}.png")
        import pymupdf
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=crop.width * 72 / 300, height=crop.height * 72 / 300)
            png = BytesIO()
            crop.save(png, format="PNG")
            page.insert_image(page.rect, stream=png.getvalue())
            gray = page.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
            assert (gray.width, gray.height) == crop.size and gray.samples == crop.tobytes()
            pdf.save(args.output / f"{name}.pdf")
        references = np.asarray(endpoints).reshape(-1, 2, 2) - origin
        methods = {"pixel-fit": fit_lines(np.asarray(crop))}
        if args.deep:
            svg = args.deep / name / "prediction.svg"
            if svg.is_file():
                nodes = ET.parse(svg).findall(".//{http://www.w3.org/2000/svg}line")
                methods["deep"] = np.asarray([
                    [float(node.attrib[key]) for key in ("x1", "y1", "x2", "y2")] for node in nodes
                ]).reshape(-1, 2, 2)
        sets["reference"].append((name, references + origin))
        results[name] = {"box": box, "reference_count": len(references)}
        for method, lines in methods.items():
            matches = score(lines, references)
            sets[method].append((name, lines + origin))
            results[name][method] = {"count": len(lines), "matches": matches,
                                     "lines": lines.tolist()}
            overlay = crop.convert("RGB")
            draw = ImageDraw.Draw(overlay, "RGBA")
            for endpoints in lines:
                draw.line(tuple(endpoints.ravel()), fill=(0, 102, 205, 210), width=2)
            for endpoints in references:
                for x, y in endpoints:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(224, 73, 15, 255), width=2)
            overlay.save(args.output / f"{name}-{method}.png")
    for method, samples in sets.items():
        if samples:
            export(args.output, method, samples)
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, result in results.items():
        for method in sets:
            if method in result:
                scores = result[method]
                print(name, method, scores["count"], scores["matches"])


if __name__ == "__main__":
    main()
