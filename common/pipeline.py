from pathlib import Path
import json, sys
from concurrent.futures import ProcessPoolExecutor
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cp46_hospital as raster
import cp47_wall_rules as rules
import skeleton_ab as ab
import skeleton_multi_contact as multi
import skeleton_local_hough as local
import skeleton_seed_trace as trace


def save(path, obj):
    path.write_text(json.dumps(obj, default=lambda a: a.tolist(), allow_nan=False))


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), 0)


def render(path, shape, layers):
    h, w = shape
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 {w} {h}",
        width=str(w),
        height=str(h),
    )
    for name, color, lines in layers:
        g = ET.SubElement(
            root,
            "g",
            id=name,
            stroke=color,
            fill="none",
            attrib={"stroke-width": str(1.5 if w < 1500 else 3)},
        )
        for line in lines:
            ET.SubElement(
                g,
                "line",
                dict(
                    zip(("x1", "y1", "x2", "y2"), map(str, np.asarray(line).flatten()))
                ),
            )
    ET.ElementTree(root).write(path)
    groups = {}
    for g in ET.parse(path).getroot():
        groups[g.get("id")] = np.array(
            [[float(e.get(k)) for k in ("x1", "y1", "x2", "y2")] for e in g]
        ).reshape(-1, 2, 2)
    for name, _, lines in layers:
        assert np.array_equal(groups[name], np.asarray(lines).reshape(-1, 2, 2))
    return groups


def mask(shape, lines):
    out = np.zeros(shape, np.uint8)
    for a, b in np.rint(lines).astype(int):
        cv2.line(out, tuple(a), tuple(b), 1)
    return out


def distance(m):
    return cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5)


def analyze(gray, out):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    sk = skeletonize(gray < 180)
    pool = []
    seeds = [dict(points=s.tolist()) for s in raster.raster_lines(gray)]
    lines, _, dist = ab.inputs(gray, seeds, sk, decisions=pool)
    print(out, len(lines), "lines", flush=True)
    edits = (
        multi.choose_multiple(
            multi.preserve_joins(
                lines, [e for e in ab.contact_options(lines, dist, sk) if e[-1]]
            )[0]
        )
        if len(lines)
        else []
    )
    base, moved = multi.apply_edits(lines, edits)
    assert not multi.broken_joins(lines, moved)
    save(out / "graph.json", dict(raw=lines, edits=edits, base=base))
    global image
    image = gray
    if len(base) > 500 and sys.platform == "linux":
        import multiprocessing

        with ProcessPoolExecutor(
            10, mp_context=multiprocessing.get_context("fork")
        ) as workers:
            features = list(workers.map(classify, base, chunksize=16))
    else:
        features = list(map(classify, base))
    save(out / "features.json", features)
    return base, features, (sk, pool, dist)


def classify(line):
    return (
        rules.predict(image, line)
        if np.linalg.norm(line[1] - line[0]) >= 8
        else {"class": "unknown", "pair": False}
    )


def proposals(base, aux, out):
    sk, pool, dist = aux
    centers = local.branch_centers(sk)
    print("branch centers", len(centers), flush=True)
    if not len(base):
        return
    candidates, _ = local.propose(sk, centers, base, pool, dist)
    _, ha, _ = local.integrate(base, candidates)
    _, sh, _, _ = trace.trace_short(base, sk, centers, dist)
    layers = [("base", "#94a3b8", base)]
    for name, color, rows in [("hough", "#c2410c", ha), ("short", "#6d28d9", sh)]:
        layers.append((name, color, [[f.start, f.end] for f in rows]))
    render(out / "proposals.svg", sk.shape, layers)
    print("review", len(ha), len(sh), flush=True)


def maps(boundary, classes, shape, final=None):
    if final is None:
        wall = np.isin(classes, [1, 2]).astype("uint8")
        final = wall - cv2.erode(wall, np.ones((3, 3), np.uint8))
    resize = lambda m: cv2.resize(
        m.astype("uint8"), shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT
    )
    return resize(boundary <= 0.95), resize(final > 0), resize(classes)


def openings(classes):
    result = []
    for name, value in [("window", 3), ("door", 4), ("portal", 5)]:
        stats = cv2.connectedComponentsWithStats((classes == value).astype("uint8"))[2]
        for x, y, w, h, _ in stats[1:]:
            if max(w, h) >= 10:
                result.append((name, [int(x), int(y), int(x + w), int(y + h)]))
    return result


def interval(box):
    x, y, X, Y = box
    return (
        [[x, (y + Y) / 2], [X, (y + Y) / 2]]
        if X - x >= Y - y
        else [[(x + X) / 2, y], [(x + X) / 2, Y]]
    )


def clip(line, boxes):
    a, b = line
    d = b - a
    spans = [(0.0, 1.0)]
    for _, box in boxes:
        lo, hi = np.array(box).reshape(2, 2)
        axis = int(np.argmax(hi - lo))
        if abs(d[1 - axis]) > 0.2 * abs(d[axis]):
            continue
        left, right = 0.0, 1.0
        for i in range(2):
            if abs(d[i]) < 1e-10:
                if not lo[i] <= a[i] <= hi[i]:
                    right = -1
            else:
                u, v = sorted(((lo[i] - a[i]) / d[i], (hi[i] - a[i]) / d[i]))
                left = max(left, u)
                right = min(right, v)
        if left < right:
            spans = [
                (u, v)
                for s, t in spans
                for u, v in [(s, min(t, left)), (max(s, right), t)]
                if v > u
            ]
    return [
        np.array([a if s == 0 else a + d * s, b if t == 1 else a + d * t])
        for s, t in spans
    ]


def assemble(gray, base, features, hints, out, manual=None, tolerance=3):
    early, final, classes = hints
    auto = openings(classes)
    save(out / "auto.json", auto)
    modes = {"auto": auto, "unprotected": []}
    if manual is not None:
        modes = {"known": manual, **modes}
    results = {}
    scores = {}
    for source, m in [("geometry", None), ("final", final), ("early", early)]:
        dist = distance(m) if m is not None else None
        support = [
            float((ab.pixels(dist, raster.sample(line)) <= tolerance).mean())
            if dist is not None
            else 0
            for line in base
        ]
        scores[source] = support
        chosen = [
            f["class"] == "wall" or (f["class"] == "unknown" and s >= 0.6)
            for f, s in zip(features, support)
        ]
        for mode, boxes in modes.items():
            walls = [
                seg
                for line, yes in zip(base, chosen)
                if yes
                for seg in clip(line, boxes)
            ]
            layers = [("walls", "#123d56", walls)]
            for name, color in [
                ("door", "#d35a0a"),
                ("window", "#008f99"),
                ("portal", "#9549b5"),
            ]:
                layers.append(
                    (name, color, [interval(b) for k, b in boxes if k == name])
                )
            key = source + "-" + mode
            results[key] = render(out / (key + ".svg"), gray.shape, layers)["walls"]
            if source == "early" and mode == "auto":
                render(
                    out / "overview.svg",
                    gray.shape,
                    [("evidence", "#b4bcc4", base), *layers],
                )
    save(out / "support.json", scores)
    print({k: len(v) for k, v in results.items()}, flush=True)
    return results


def hospital():
    gray = read("inputs/scan.png")
    stage = Path("inputs/preprocess")
    hints = maps(
        *(
            np.load(stage / k / "hospital.npy")
            for k in ["boundary_pred", "refined_heuristic"]
        ),
        gray.shape,
    )
    out = Path("results/hospital")
    base, f, aux = analyze(gray, out)
    assemble(gray, base, f, hints, out, tolerance=7)
    proposals(base, aux, out)


if __name__ == "__main__":
    hospital()
