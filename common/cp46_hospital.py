"""Hospital pilot. Coordinates in outputs are central-wing native pixels, with CAD Y up."""
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

OUT = Path("results")
SOURCE = Path("inputs/scan.png")


def sample(line):
    a, b = line
    return np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a))) + 1))


def straighten(points, distance, others):
    from shapely.geometry import LineString, LinearRing, Polygon

    ring = LinearRing(points)
    if len(points) < 4 or not ring.is_simple:
        return points, 0
    removed = set()
    for i, middle in enumerate(points):
        first, last = (i-1) % len(points), (i+1) % len(points)
        if first in removed or last in removed or len(points)-len(removed) <= 3:
            continue
        a, b = points[first], points[last]
        chord = LineString([a, b])
        ab = b-a
        if np.linalg.norm(ab) < 24 or not 0 < (middle-a)@ab < ab@ab:
            continue
        offset = abs((middle[0]-a[0])*ab[1] - (middle[1]-a[1])*ab[0]) / chord.length
        if offset > 3:
            continue
        x, y = np.rint(sample([a, b])).astype(int).T
        if np.max(distance[y, x]) > 2:
            continue
        zone = Polygon([a, middle, b]).buffer(.1)
        if any(zone.intersects(other) for other in others):
            continue
        trial = [p for j, p in enumerate(points) if j not in removed and j != i]
        if LinearRing(trial).is_simple:
            removed.add(i)
    return np.array([p for j, p in enumerate(points) if j not in removed]), len(removed)


def raster_lines(scan):
    lines = []
    for transpose in (False, True):
        raw = (scan.T if transpose else scan) < 128
        kernel = np.ones((1, 35), np.uint8)
        opened = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, kernel,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if h > 10 or w < 35:
                continue
            block = labels[y:y+h, x:x+w] == label
            widths = block.sum(axis=1)
            rows = np.flatnonzero(widths == widths.max())
            row = rows[len(rows)//2]
            cols = np.flatnonzero(block[row])
            if not raw[y+row, x+cols[0]:x+cols[-1]+1].all():
                continue
            pair = np.array([[x+cols[0], y+row], [x+cols[-1], y+row]], float)
            lines.append(pair[:, ::-1] if transpose else pair)
    return lines


def supported(edge, lines):
    points = sample(edge)
    axis = edge[1]-edge[0]
    for a, b in lines:
        v = b-a
        if abs(axis@v) < .998 * np.linalg.norm(axis)*np.linalg.norm(v):
            continue
        t = np.clip((points-a)@v / (v@v), 0, 1)
        if np.mean(np.linalg.norm(points-a-t[:,None]*v, axis=1) <= 4) >= .9:
            return True
    return False


def main():
    import ezdxf
    from shapely.geometry import LineString, LinearRing
    from cp18_benchmark import export_blueprint, save_dxf

    scan = cv2.imread(str(SOURCE), 0)
    mask = np.load("blueprint/data/preprocess/refined_heuristic/hospital.npy")
    scale = np.array(scan.shape[::-1])/mask.shape[::-1]
    baseline = OUT/"hospital-blueprint.dxf"
    export_blueprint(mask, baseline)
    doc = ezdxf.readfile(baseline)
    rings = []
    for e in doc.modelspace():
        p = (np.array(e.get_points("xy"))*[1,-1]+.5)*scale-.5
        e.set_points(p*[1,-1], format="xy")
        rings.append((e,p))
    def save(name):
        save_dxf(doc, OUT/name, scan.shape[::-1], len(doc.modelspace()))
    save(baseline.name)
    distance = cv2.distanceTransform((scan>=128).astype(np.uint8), cv2.DIST_L2, 5)
    shapes = [LinearRing(p) for _, p in rings]
    original_edges = []
    wall_edges = []
    n_removed = 0
    for i,(entity,points) in enumerate(rings):
        if entity.dxf.layer != "WALL":
            continue
        original_edges.extend(np.stack([points, np.roll(points,-1,axis=0)],axis=1))
        new, count = straighten(points, distance, shapes[:i]+shapes[i+1:])
        entity.set_points(new*[1,-1], format="xy")
        shapes[i] = LinearRing(new)
        wall_edges.extend(np.stack([new, np.roll(new,-1,axis=0)],axis=1))
        n_removed += count
    save("hospital-straightened.dxf")
    doc.layers.new("RASTER_CANDIDATE", dxfattribs={"color":3})
    totals = dict(layers=dict(Counter(e.dxf.layer for e,_ in rings)), full_scan=list(scan.shape[::-1]),
                  blueprint_input=list(mask.shape[::-1]), removed_vertices=n_removed, regions={})
    for name, ref in json.loads(Path("reference.json").read_text()).items():
        x,y,w,h = ref["box"]
        tile = scan[y:y+h,x:x+w]
        origin = np.array([x,y])
        before = [p-origin for p in original_edges]
        base = [p-origin for p in wall_edges if np.all(p.max(0)>=origin-5) and
                np.all(p.min(0)<=origin+[w+5,h+5])]
        lines = [p for p in raster_lines(tile) if not supported(p,base)]
        for p in lines:
            a,b = (p+origin)*[1,-1]
            doc.modelspace().add_line(a,b,dxfattribs={"layer":"RASTER_CANDIDATE"})
        targets = np.array(ref["edges"]).reshape(-1,2,2)
        gaps = [LineString(np.array(g).reshape(2,2)) for g in ref["gaps"]]
        totals["regions"][name] = dict(candidates=len(lines), targets=len(targets),
            covered_before=sum(supported(p,before) for p in targets),
            covered_straightened=sum(supported(p,base) for p in targets),
            covered_after=sum(supported(p,base+lines) for p in targets),
            matched_both_ends_after=sum(any(
                min(np.linalg.norm(p-q,axis=1).max(), np.linalg.norm(p-q[::-1],axis=1).max()) <= 6
                for q in base+lines) for p in targets),
            candidate_gap_crossings=sum(LineString(p).intersects(g) for p in lines for g in gaps))
        raw = cv2.cvtColor(tile,cv2.COLOR_GRAY2BGR)
        view = raw.copy()
        for p in base:
            cv2.line(view,*np.rint(p).astype(int),(245,110,25),2)
        after = view.copy()
        for p in lines:
            cv2.line(after,*np.rint(p).astype(int),(20,155,35),2)
        assert cv2.imwrite(str(OUT/f"{name}.png"), np.hstack([raw,view,after]))
    save("hospital-candidates.dxf")
    (OUT/"metrics.json").write_text(json.dumps(totals,indent=2))
    print(totals)


if __name__ == "__main__":
    main()
