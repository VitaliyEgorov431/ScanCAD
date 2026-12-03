"""Recover a raster-supported prefix of a previously rejected Hough proposal."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize

from skeleton_ab import (
    COS, ROOT, agrees, covered_reference, cross, evidence, geometry, graph_nodes,
    inputs, norm, pixels, sample, save, unit,
)
from skeleton_multi_contact import apply_edits, compare, nearest_compatible, score

OUT = ROOT / "local-hough"
PARALLEL = np.cos(np.deg2rad(10))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def branch_centers(sk):
    height, width = sk.shape
    pad = np.pad(sk, 1)
    offsets = [(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0),(0,0)]
    ring = [pad[y:y+height,x:x+width] for y,x in offsets]
    groups = sum((current & ~ring[i-1]).astype("uint8") for i,current in enumerate(ring))
    marks = sk & (groups >= 3)
    marks[:10] = marks[-10:] = False
    marks[:,:10] = marks[:,-10:] = False
    return cv2.connectedComponentsWithStats(marks.astype("uint8"), connectivity=8)[3][1:]


def parallel_coverage(points, direction, line_geometry):
    starts, axes, lengths = line_geometry
    ends = starts + axes*lengths[:,None]
    near = ((np.maximum(starts,ends) >= points.min(axis=0)-2) &
            (np.minimum(starts,ends) <= points.max(axis=0)+2)).all(axis=1)
    use = near & (np.abs(axes @ direction) >= PARALLEL)
    if not use.any():
        return np.zeros(len(points),dtype=bool)
    delta = points[:,None,:]-starts[use]
    along = np.clip(np.sum(delta*axes[use],axis=-1),0,lengths[use])
    return (norm(delta-along[:,:,None]*axes[use])<=2).any(axis=1)


def supported_prefix(hit, ray, lo, hi, inkdist, line_geometry):
    distances = np.linspace(0, hi, int(np.ceil(hi*2))+1)
    points = hit+distances[:,None]*ray
    on_ink = pixels(inkdist,points)<=1
    covered = parallel_coverage(points,ray,line_geometry)
    stop = np.flatnonzero(~on_ink | covered)
    end = int(stop[0])-1 if len(stop) else len(points)-1
    if end < 0 or distances[end] < 8:
        return None
    retained = max(0., distances[end]-max(0.,lo))
    if hi-lo-retained < 2:
        return None
    cause = "raw_end"
    if len(stop):
        cause = "ink" if not on_ink[stop[0]] else "overlap"
    return points[end], float(distances[end]), cause


@dataclass(frozen=True)
class Fragment:
    seed_id: int
    trunk: int
    raw_id: int
    start: tuple
    end: tuple
    center_offset: float
    length: float
    stop: str


def propose(sk, centers, base, decisions, inkdist):
    ids = [i for i,row in enumerate(decisions) if row["reason"] != "kept"]
    rejected = np.array([decisions[i]["line"] for i in ids],dtype=float).reshape(-1,2,2)
    rs, ru, rl = geometry(rejected)
    base_geometry = geometry(base)
    bs, bu, bl = base_geometry
    candidates = []
    counters = Counter()
    for seed_id,seed in enumerate(centers):
        arms = evidence(sk,seed)
        if len(arms) != 3:
            continue
        counters["three_arm_centers"] += 1
        alignment = arms @ bu.T
        bt = np.sum((seed-bs)*bu,axis=1)
        trunks = np.flatnonzero((np.abs(cross(seed-bs,bu))<=3) & (bt>=5) & (bl-bt>=5) &
                                (alignment.max(axis=0)>=COS) & (alignment.min(axis=0)<=-COS))
        rt = np.sum((seed-rs)*ru,axis=1)
        nearby = np.flatnonzero((np.abs(cross(seed-rs,ru))<=3) & (rt>=-5) & (rt<=rl+5))
        for trunk in trunks:
            for idx in nearby:
                den = cross(bu[trunk],ru[idx])
                if abs(den)<=.5:
                    continue
                along = cross(rs[idx]-bs[trunk],ru[idx])/den
                hit = bs[trunk]+along*bu[trunk]
                offset = float(norm(hit-seed))
                if min(along,bl[trunk]-along)<8 or offset>3:
                    continue
                if np.any(hit<10) or np.any(hit>=np.array(sk.shape[::-1])-10):
                    continue
                projected = (hit-rs[idx]) @ ru[idx]
                if projected < -2 or projected > rl[idx]+2:
                    continue
                for ray in (ru[idx], -ru[idx]):
                    lo,hi = sorted((rejected[idx]-hit) @ ray)
                    if hi<8:
                        continue
                    directions = np.array([ray,bu[trunk],-bu[trunk]])
                    if not agrees(directions,arms) or not agrees(directions,evidence(sk,hit)):
                        continue
                    counters["directional_matches"] += 1
                    piece = supported_prefix(hit,ray,lo,hi,inkdist,base_geometry)
                    if piece is not None:
                        end,length,cause = piece
                        candidates.append(Fragment(seed_id,int(trunk),ids[idx],tuple(hit),tuple(end),
                                                   offset,length,cause))
    return candidates, counters


def integrate(base, candidates):
    occupied = {tuple(p) for line in base for p in line}
    old_centers = [p for p,_ in graph_nodes(base)]
    seeds, selected = set(), []
    skip = Counter()
    for f in sorted(candidates,key=lambda x:(x.center_offset,-x.length,x.raw_id,x.trunk,x.seed_id)):
        if f.seed_id in seeds or f.start in occupied or f.end in occupied:
            skip["occupied"] += 1
            continue
        if any(norm(np.subtract(f.start,p))<=2 for p in old_centers):
            skip["near_other_contact"] += 1
            continue
        a,b = np.array([f.start,f.end])
        if selected:
            others = np.array([[s.start,s.end] for s in selected])
            if parallel_coverage(sample(a,b),unit(b-a),geometry(others)).any():
                skip["new_overlap"] += 1
                continue
        seeds.add(f.seed_id)
        selected.append(f)
        occupied.update([f.start,f.end])
        old_centers.append(a)
    if not selected:
        return base.copy(), selected, skip
    branches = np.array([[f.start,f.end] for f in selected])
    augmented = np.concatenate((base,branches))
    edits = [(0,len(base)+i,0,f.trunk,f.start,True) for i,f in enumerate(selected)]
    vector,moved = apply_edits(augmented,edits)
    assert np.array_equal(moved,augmented)
    return vector, selected, skip


def incidence(vector):
    edges = defaultdict(list)
    for a,b in vector:
        if norm(a-b)>1e-6:
            edges[tuple(a)].append(unit(b-a))
            edges[tuple(b)].append(unit(a-b))
    return edges


def verify_export(base, vector, selected):
    before, after = incidence(base), incidence(vector)
    for point,rays in before.items():
        remaining = list(after.get(point,[]))
        assert len(remaining)==len(rays), ("changed degree",point)
        for r in rays:
            index = next((i for i,v in enumerate(remaining) if norm(r-v)<1e-7),None)
            assert index is not None, ("changed original ray",point)
            remaining.pop(index)
    new_nodes = {tuple(p) for p,_ in graph_nodes(vector)} - {tuple(p) for p,_ in graph_nodes(base)}
    assert new_nodes == {f.start for f in selected}


def generate(sheet,key):
    folder = OUT/sheet
    folder.mkdir(exist_ok=True,parents=True)
    gray = np.array(Image.open(ROOT/"pages"/(sheet+".png")).convert("L"))
    sk = skeletonize(gray<180)
    pool = []
    lines,_,inkdist = inputs(gray,read(ROOT/"blueprint"/(key+".json")),sk,decisions=pool)
    assert np.array_equal(lines,np.array(read(ROOT/sheet/"Hough.json"))), "Hough replay mismatch"
    base = np.array(read(ROOT/"multi-contact"/sheet/"B_preserve.json"))
    centers = branch_centers(sk)
    options,counts = propose(sk,centers,base,pool,inkdist)
    vector,accepted,skip = integrate(base,options)
    save(folder/"control.json",base.tolist())
    save(folder/"local.json",vector.tolist())
    save(folder/"hough.json",pool)
    save(folder/"centers.json",centers.tolist())
    save(folder/"options.json",[asdict(f) for f in options])
    save(folder/"accepted.json",[asdict(f) for f in accepted])
    verify_export(np.array(read(folder/"control.json")),np.array(read(folder/"local.json")),accepted)
    return dict(raw=len(pool),raw_decisions=dict(Counter(r["reason"] for r in pool)),centers=len(centers),
                **counts,options=len(options),selected=len(accepted),skipped=dict(skip))


def context_image(gray, raw, fragment):
    geometry_points = np.vstack((raw,fragment))
    lo = np.maximum(0,np.floor(geometry_points.min(axis=0)).astype(int)-8)
    hi = np.minimum(gray.shape[::-1],np.ceil(geometry_points.max(axis=0)).astype(int)+9)
    view = Image.fromarray(gray).crop((*lo,*hi)).convert("RGB")
    factor = min(3.,540/max(view.size))
    view = view.resize(tuple(max(1,round(n*factor)) for n in view.size),Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(view)
    for segment,color,width in [(raw,"#b46224",3),(fragment,"#006d63",2)]:
        draw.line([tuple((p-lo+.5)*factor) for p in segment],fill=color,width=width)
    return view


def evaluate(sheet,counts,html_rows):
    folder = OUT/sheet
    control,vector = (np.array(read(folder/f)) for f in ["control.json","local.json"])
    accepted,pool = read(folder/"accepted.json"),read(folder/"hough.json")
    gray = np.array(Image.open(ROOT/"pages"/(sheet+".png")).convert("L"))
    ref = read(ROOT/sheet/"reference.json")
    truth = [(np.array(p),np.array(s)) for p,s in ref["junctions"]]
    model = ezdxf.readfile(ROOT/"references"/(sheet+".dxf"))
    cad = np.array([[tuple(e.dxf.start)[:2],tuple(e.dxf.end)[:2]] for e in model.modelspace().query("LINE")])*[1,-1]
    cad_geometry = geometry(cad)
    covered = covered_reference(cad,control)
    _,old_pairs,old = score(control,truth,cad,gray,ref["gaps"],covered)
    nodes,pairs,new = score(vector,truth,cad,gray,ref["gaps"],covered)
    node_index = {tuple(p):i for i,(p,_) in enumerate(nodes)}
    old_ids,new_ids = set(old_pairs.values()),set(pairs.values())
    details = []
    for i,f in enumerate(accepted):
        a,b = np.array([f["start"],f["end"]])
        pts = sample(a,b)
        support = float(parallel_coverage(pts,unit(b-a),cad_geometry).mean())
        node = node_index[tuple(a)]
        distance,k = nearest_compatible(a,nodes[node][1],truth)
        raw = pool[f["raw_id"]]
        row = dict(**f,reason=raw["reason"],ref_id=pairs.get(node),nearest_ref=k,error_px=distance,
                   new_ref=pairs.get(node) in (new_ids-old_ids),cad_line_fraction=support)
        details.append(row)
        compare(gray,a,control,vector,cad,truth[k][0] if k is not None else None).save(folder/f"local-{i}.png")
        context_image(gray,np.array(raw["line"]),np.array([a,b])).save(folder/f"context-{i}.png")
        status = "совпадение" if node in pairs else "нет совпадения"
        reason = "поддержка растром" if raw["reason"]=="ink" else "перекрытие"
        err = f"{distance:.2f} px" if distance is not None else "нет совместимого Т"
        html_rows.append((node in pairs,
                          f"<figure id='{sheet}-{i}'><figcaption>{sheet} · ({a[0]:.1f}, {a[1]:.1f}) · {status} · "
                          f"{err} · исходный отказ — {reason} · длина {f['length']:.1f} px · "
                          f"поддержка прямыми CAD {support:.0%}</figcaption>"
                          f"<img loading='lazy' src='{sheet}/local-{i}.png'><br>"
                          f"<img loading='lazy' src='{sheet}/context-{i}.png'></figure>"))
    save(folder/"assessment.json",details)
    return dict(generation=counts,reference_T=len(truth),protected_gaps=len(ref["gaps"]),control=old,local=new,
                gained=sorted(new_ids-old_ids),lost=sorted(old_ids-new_ids),
                branch_CAD_90=sum(r["cad_line_fraction"]>=.9 for r in details),
                by_reason={reason:dict(added=sum(r["reason"]==reason for r in details),
                                       new_T=sum(r["reason"]==reason and r["new_ref"] for r in details))
                           for reason in ("ink","overlap")})


def main():
    sizes=read(ROOT/"sizes.json")
    counts={}
    for key,meta in sizes.items():
        sheet=Path(meta["source"]).stem
        assert hashlib.sha256((ROOT/"pages"/meta["source"]).read_bytes()).hexdigest()==meta["input_sha256"]
        counts[sheet]=generate(sheet,key)
    html_rows=[]
    result={sheet:evaluate(sheet,v,html_rows) for sheet,v in counts.items()}
    save(OUT/"scores.json",result)
    intro=("<!doctype html><meta charset=utf-8><title>Локальные фрагменты Хафа</title>"
           "<style>body{font:16px system-ui;max-width:780px;margin:2em auto}img{max-width:100%}"
           "figure{margin:2em 0}figcaption{margin-bottom:.4em}</style><h1>Проверка добавленных фрагментов</h1>"
           "<p>Верхний ряд — растр, контроль, опыт и прямые CAD. Кружок на CAD показывает ближайший "
           "Т с совместимыми направлениями. Внизу виден весь исходный кандидат (оранжевый) и "
           "добавленный фрагмент (зелёный).</p>")
    sections = [intro]
    for status,title in ((False,"Новые узлы без совпадения"), (True,"Новые узлы с совпадением")):
        rows = [figure for matched,figure in html_rows if matched == status]
        sections.extend([f"<h2>{title} ({len(rows)})</h2>", *rows])
    (OUT/"review.html").write_text("\n".join(sections),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
