"""Re-evaluate branch contacts on the frozen Blueprint + Hough vectors."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize

from skeleton_ab import (
    ROOT, agrees, contact_options, covered_reference, disjoint_contacts, graph_nodes,
    match_pairs, norm, pixels, save, unit,
)

OUT = ROOT / "multi-contact"


def choose_multiple(options):
    """Reserve each branch once. Distinct branches may share an unchanged through line."""
    branches = set()
    splits = defaultdict(list)
    centers = set()
    chosen = []
    for edit in sorted(options):
        _, branch, _, trunk, point, passed = edit
        if not passed or branch in branches or branch in splits or trunk in branches:
            continue
        if tuple(point) in centers or any(norm(np.subtract(point, other)) <= 2 for other in splits[trunk]):
            continue
        branches.add(branch)
        centers.add(tuple(point))
        splits[trunk].append(point)
        chosen.append(edit)
    return chosen


def preserve_joins(lines, options):
    """Keep occupied endpoints fixed; reserve the degree-three slot at the contact."""
    incident = defaultdict(set)
    for i, line in enumerate(lines):
        for tip, point in enumerate(line):
            incident[tuple(point)].add((i, tip))
    eligible, rejected = [], []
    for edit in options:
        _, branch, tip, _, point, passed = edit
        if not passed:
            continue
        old = tuple(lines[branch,tip])
        target = tuple(point)
        if old != target and len(incident[old]) > 1:
            rejected.append(dict(edit=edit, reason="would_disconnect_shared_tip"))
        elif incident.get(target,set()) - {(branch,tip)}:
            rejected.append(dict(edit=edit, reason="extra_incident_edge_at_contact"))
        else:
            eligible.append(edit)
    return eligible, rejected


def apply_edits(lines, edits):
    moved = lines.copy()
    splits = defaultdict(list)
    for _, branch, tip, trunk, point, _ in edits:
        moved[branch, tip] = point
        splits[trunk].append(point)
    result = moved.copy()
    tails = []
    for trunk, points in splits.items():
        start, end = lines[trunk]
        ordered = sorted(points, key=lambda p: (p-start) @ (end-start))
        vertices = np.vstack([start, ordered, end])
        lengths = norm(np.diff(vertices, axis=0))
        assert (lengths > 0).all() and np.isclose(lengths.sum(), norm(end-start), atol=1e-8, rtol=0)
        result[trunk] = vertices[:2]
        tails.extend(zip(vertices[1:-1], vertices[2:]))
    if tails:
        result = np.concatenate((result, tails))
    return result, moved


def broken_joins(lines, moved):
    """Pairs of originally coincident source endpoints separated by a tip edit."""
    ends = defaultdict(list)
    for i, line in enumerate(lines):
        for tip, point in enumerate(line):
            ends[tuple(point)].append((i, tip))
    return [(u, v) for group in ends.values() for u, v in combinations(group, 2)
            if not np.array_equal(moved[u], moved[v])]


def canonical(lines):
    return sorted(tuple(sorted(map(tuple, segment))) for segment in lines)


def nearest_compatible(point, rays, truth):
    return min(((float(norm(point-q)), k) for k,(q,s) in enumerate(truth) if agrees(rays,s)),
               default=(None,None))


def compare(gray, point, before, after, cad, truth_point):
    # Identical zoom and crop for raster, two vector exports and CAD LINE entities.
    radius, zoom = 22, 4
    size = (2 * radius + 1) * zoom
    x, y = np.rint(point).astype(int) - radius
    patch = Image.fromarray(gray).crop((x, y, x+2*radius+1, y+2*radius+1))
    patch = patch.resize((size, size), Image.Resampling.NEAREST).convert("RGB")
    image = Image.new("RGB", (4*size, size))
    image.paste(patch, (0, 0))
    origin = np.array([x, y])
    for column, (lines, dot) in enumerate(((before,point), (after,point), (cad,truth_point)), 1):
        view = Image.blend(patch, Image.new("RGB", patch.size, "white"), .73)
        draw = ImageDraw.Draw(view)
        visible = ((lines.max(axis=1) >= origin-1) & (lines.min(axis=1) <= origin+2*radius+1)).all(axis=1)
        for line in lines[visible]:
            xy = (line-origin+.5)*zoom
            draw.line([tuple(p) for p in xy], fill=(24,95,142), width=2)
        if dot is not None:
            cx,cy = (np.array(dot)-origin+.5)*zoom
            draw.ellipse((cx-6,cy-6,cx+6,cy+6), outline=(190,64,28), width=2)
        image.paste(view,(column*size,0))
    return image


def score(vector, truth, cad, gray, gaps, originally_covered):
    nodes = graph_nodes(vector)
    pairs = dict(match_pairs(nodes, truth))
    covered = covered_reference(cad, vector)
    occupied = np.zeros_like(gray)
    for a,b in vector:
        cv2.line(occupied, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), 255, 1)
    hits = pixels(occupied, np.array(gaps)) != 0 if gaps else []
    return nodes, pairs, dict(nodes=len(nodes), matched=len(pairs), unmatched=len(nodes)-len(pairs),
                              lost_lines=sorted(originally_covered-covered),
                              covered_lines=len(covered), gap_hits=int(np.count_nonzero(hits)))


def run(sheet, html_rows):
    folder = ROOT/sheet
    out = OUT/sheet
    out.mkdir(parents=True,exist_ok=True)
    lines = np.array(json.loads((folder/"Hough.json").read_text()))
    gray = np.array(Image.open(ROOT/"pages"/(sheet+".png")).convert("L"))
    sk = skeletonize(gray < 180)
    dist = cv2.distanceTransform((gray >= 180).astype("uint8"), cv2.DIST_L2, 5)
    options = contact_options(lines, dist, sk)
    legacy = [e for e in disjoint_contacts(options) if e[-1]]
    approved = [e for e in options if e[-1]]
    guarded, rejected = preserve_joins(lines, approved)
    groups = {"B":legacy, "B_first":disjoint_contacts(approved), "B_multi":choose_multiple(approved),
              "B_preserve":choose_multiple(guarded)}
    stored = json.loads((folder/"reference.json").read_text())
    truth = [(np.array(p),np.array(s)) for p,s in stored["junctions"]]
    cad = np.array([[tuple(e.dxf.start)[:2],tuple(e.dxf.end)[:2]]
                    for e in ezdxf.readfile(ROOT/"references"/(sheet+".dxf")).modelspace().query("LINE")])*[1,-1]
    originally_covered = covered_reference(cad, lines)
    baseline = np.array(json.loads((folder/"B.json").read_text()))
    baseline_points = {tuple(p) for p,_ in graph_nodes(baseline)}
    save(out/"contacts.json",{name: edits for name,edits in groups.items()})
    save(out/"rejected-by-join-check.json",rejected)
    result = {}
    baseline_ids = set()
    for name, edits in groups.items():
        vector, moved = apply_edits(lines, edits)
        if name == "B":
            assert canonical(vector) == canonical(baseline), f"{sheet}: baseline differs"
            vector = baseline
        else:
            path = out/(name+".json")
            save(path,vector.tolist())
            vector = np.array(json.loads(path.read_text()))
        nodes,pairs,metrics = score(vector,truth,cad,gray,stored["gaps"],originally_covered)
        ids = set(pairs.values())
        if name == "B":
            baseline_ids = ids
        metrics.update(edits=len(edits), retained_B=len(ids & baseline_ids),
                       new_matches=len(ids - baseline_ids), lost_B=sorted(baseline_ids-ids),
                       separated_endpoint_pairs=broken_joins(lines,moved))
        result[name] = metrics
        if name == "B_preserve":
            kept = {tuple(p) for p,_ in nodes}
            assert not metrics["separated_endpoint_pairs"]
            assert all(tuple(edit[4]) in kept for edit in edits)
            for idx, record in enumerate(rejected):
                _,branch,tip,trunk,point,_ = record["edit"]
                p = np.array(point)
                u = unit(lines[trunk,1]-lines[trunk,0])
                rays = np.array([unit(lines[branch,1-tip]-p), u, -u])
                _,k = nearest_compatible(p,rays,truth)
                nearest = truth[k][0] if k is not None else None
                raw_vector = np.array(json.loads((out/"B_multi.json").read_text()))
                crop = f"join-check-{idx}.png"
                compare(gray,p,baseline,raw_vector,cad,nearest).save(out/crop)
                reason = ("размыкание общего конца" if record["reason"]=="would_disconnect_shared_tip"
                          else "дополнительное ребро в контакте")
                html_rows.append(f"<figure><img src='{sheet}/{crop}'><figcaption>{sheet} · "
                                 f"({p[0]:.1f}, {p[1]:.1f}) · исключено проверкой связности — {reason}"
                                 "</figcaption></figure>")
        if name != "B_multi":
            continue
        details = []
        for i,(p,rays) in enumerate(nodes):
            if tuple(p) in baseline_points:
                continue
            err,k = nearest_compatible(p,rays,truth)
            details.append(dict(point=p.tolist(), matched=i in pairs, reference_id=pairs.get(i),
                                nearest_same_directions=k, distance_px=err))
            crop = f"node-{i}.png"
            compare(gray,p,baseline,vector,cad,truth[k][0] if k is not None else None).save(out/crop)
            error = f"{err:.2f} px" if err is not None else "нет соответствия по направлению"
            status = "совпал" if i in pairs else "вне критерия"
            html_rows.append(f"<figure><img src='{sheet}/{crop}'><figcaption>{sheet} · "
                             f"({p[0]:.1f}, {p[1]:.1f}) · {status} · {error}</figcaption></figure>")
        save(out/"new-nodes.json", details)
    return result


if __name__ == "__main__":
    html_rows = []
    sheets = [Path(row["source"]).stem for row in json.loads((ROOT/"sizes.json").read_text()).values()]
    summary = {sheet:run(sheet, html_rows) for sheet in sheets}
    save(OUT/"scores.json",summary)
    intro = ("<!doctype html><meta charset=utf-8><title>Новые Т-стыки</title>"
             "<style>body{font:16px system-ui;max-width:780px;margin:2em auto}img{max-width:100%}"
             "figure{margin:2em 0}figcaption{margin-top:.4em}</style><h1>Новые Т-стыки</h1>"
             "<p>Слева направо — исходный растр, исходный B, несколько стыков на ребре и прямые CAD. "
             "Кружок на векторных панелях отмечает место проверки, на панели CAD — ближайший "
             "эталонный Т с совместимыми направлениями. Допуск совпадения составляет 2 px.</p>")
    (OUT/"review.html").write_text(intro+"\n".join(html_rows), encoding="utf-8")
    print(json.dumps(summary,indent=2))
