"""Paired graphic T-junction experiment. Pixel coordinates, full 1024 px sheets."""
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import json
import html

import cv2
import ezdxf
import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

ROOT = Path(__file__).parent / "output/skeleton-ab-03"
COS = np.cos(np.deg2rad(22.5))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-12)


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def geometry(lines):
    delta = lines[:, 1] - lines[:, 0]
    return lines[:, 0], unit(delta), norm(delta)


def sample(a, b):
    return np.linspace(a, b, max(2, int(np.ceil(norm(b-a)*2))+1))


def pixels(arr, pts):
    x, y = np.rint(pts).astype(int).T
    return arr[y.clip(0, arr.shape[0]-1), x.clip(0, arr.shape[1]-1)]


def agrees(first, second):
    return len(first) == len(second) == 3 and any(
        np.min(np.sum(first * second[list(order)], axis=1)) >= COS
        for order in permutations(range(3)))


def evidence(sk, p):
    x, y = np.rint(p).astype(int)
    patch = sk[y-8:y+9, x-8:x+9]
    yy, xx = np.indices(patch.shape)
    offsets = np.stack((xx+x-8, yy+y-8), axis=-1)-p
    r = norm(offsets)
    components, _ = label(patch & (r <= 8), np.ones((3,3)))
    nearest = np.where((components > 0) & (r <= 3), r, np.inf)
    if not np.isfinite(nearest).any():
        return []
    center = components[np.unravel_index(nearest.argmin(), nearest.shape)]
    groups, n = label((components == center) & (r >= 5), np.ones((3,3)))
    return np.array([unit(offsets[groups == i].mean(axis=0)) for i in range(1,n+1)])


def inputs(gray, contours, sk, *, decisions=None):
    lines = [seg for row in contours for seg in zip(row["points"], row["points"][1:]) if seg[0]!=seg[1]]
    base = len(lines)
    occupied = np.zeros_like(gray)
    for a,b in lines:
        cv2.line(occupied, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), 255, 5)
    inkdist = cv2.distanceTransform((gray >= 180).astype("uint8"),cv2.DIST_L2,5)
    cv2.setRNGSeed(0)
    found = cv2.HoughLinesP(sk.astype("uint8"),1,np.pi/180,16,minLineLength=35,maxLineGap=20)
    for a,b in ([] if found is None else sorted(found.reshape(-1,2,2).tolist(),key=lambda s:-norm(np.subtract(*s)))):
        pts = sample(np.array(a),np.array(b))
        support = float((pixels(inkdist,pts)<=1).mean())
        overlap = float((pixels(occupied,pts)>0).mean())
        reason = "ink" if support < .98 else ("overlap" if overlap > .2 else "kept")
        if decisions is not None:
            decisions.append(dict(line=[a,b], support=support, overlap=overlap, reason=reason))
        if reason != "kept":
            continue
        lines.append([a,b])
        cv2.line(occupied,tuple(a),tuple(b),255,5)
    return np.array(lines,dtype=float).reshape(-1,2,2),base,inkdist


def contact_options(lines, inkdist, sk):
    a,u,length = geometry(lines)
    options = []
    for i,seg in enumerate(lines):
        if length[i]<12:
            continue
        for tip,p in enumerate(seg):
            direction = unit(seg[1-tip]-p)
            den = cross(direction,u)
            valid = (np.abs(den)>.5) & (length>=16)
            ids = np.flatnonzero(valid)
            t = cross(a[ids]-p,u[ids])/den[ids]
            for j,step in zip(ids[np.abs(t)<=5],t[np.abs(t)<=5]):
                hit = p+direction*step
                if np.any(hit<10) or np.any(hit>=np.array(sk.shape[::-1])-10):
                    continue
                along = (hit-a[j])@u[j]
                if min(along,length[j]-along)<8 or np.max(pixels(inkdist,sample(p,hit)))>1:
                    continue
                rays = np.array([direction,u[j],-u[j]])
                options.append((round(abs(step),6),i,tip,int(j),hit.tolist(),bool(agrees(rays,evidence(sk,hit)))))
    return options


def disjoint_contacts(options):
    chosen,used = [],set()
    for item in sorted(options):
        _,i,tip,j,*_ = item
        if i not in used and j not in used:
            chosen.append(item)
            used.update([i,j])
    return chosen


def contacts(lines, inkdist, sk):
    return disjoint_contacts(contact_options(lines, inkdist, sk))


def graph_nodes(lines):
    incident = defaultdict(list)
    for a,b in lines:
        if norm(a-b)<1e-6:
            continue
        for p,q in ((a,b),(b,a)):
            incident[tuple(p)].append(unit(q-p))
    return [(np.array(p),np.array(rays)) for p,rays in incident.items() if len(rays)==3 and
            min(np.dot(rays[i],rays[j]) for i,j in ((0,1),(0,2),(1,2))) < -COS]


def reference(lines,gray):
    a,u,length = geometry(lines)
    truth,gaps = [],set()
    for p in np.unique(lines.reshape(-1,2).round(4),axis=0):
        if np.any(p<10) or np.any(p>=np.array(gray.shape[::-1])-10):
            continue
        t = np.sum((p-a)*u,axis=1)
        near = np.abs(cross(p-a,u))<=.65
        rays = []
        for j in np.flatnonzero(near & (t>=-.65) & (t<=length+.65)):
            for v,extent in ((u[j],length[j]-t[j]),(-u[j],t[j])):
                if extent>=5 and all(v@old<.98 for old in rays):
                    rays.append(v)
        if len(rays)==3 and min(np.dot(rays[i],rays[j]) for i,j in ((0,1),(0,2),(1,2)))<-.98 and all(norm(p-q)>1 for q,_ in truth):
            truth.append((p,np.array(rays)))
        if len(rays)==1:
            v=-rays[0]
            ids=np.flatnonzero((np.abs(cross(v,u))>.5) & (length>=16))
            steps=cross(a[ids]-p,u[ids])/cross(v,u[ids])
            for j,s in zip(ids,steps):
                if 2<s<=5 and 8<(p+s*v-a[j])@u[j]<length[j]-8:
                    mid=p+s*v/2
                    if pixels(gray,mid[None])[0]>=245:
                        gaps.add(tuple(mid.round(3)))
    return truth, sorted(gaps)


def match_pairs(nodes,truth):
    pairs=sorted((norm(p-q),i,j) for i,(p,r) in enumerate(nodes) for j,(q,s) in enumerate(truth)
                 if norm(p-q)<=2 and agrees(r,s))
    left,right=set(),set()
    matches=[]
    for _,i,j in pairs:
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
            matches.append((i,j))
    return matches


def match(nodes,truth):
    return {j for _,j in match_pairs(nodes,truth)}


def covered_reference(cad,vector):
    a,u,length=geometry(vector)
    covered=set()
    for i,(p,q) in enumerate(cad):
        size=norm(q-p)
        if size<8:
            continue
        v=(q-p)/size
        ids=np.flatnonzero((np.abs(u@v)>.985) & (np.abs(cross(a-p,v))<=2))
        pts=sample(p,q)
        hit=np.zeros(len(pts),bool)
        for j in ids:
            t=(pts-a[j])@u[j]
            hit |= (t>=0) & (t<=length[j]) & (np.abs(cross(pts-a[j],u[j]))<=2)
        if hit.mean()>=.9:
            covered.add(i)
    return covered


def run(sheet,key,only_hough=False):
    out=(ROOT/"no-blueprint" if only_hough else ROOT)/sheet
    out.mkdir(exist_ok=True,parents=True)
    gray=np.array(Image.open(ROOT/"pages"/(sheet+".png")).convert("L"))
    sk=skeletonize(gray<180)
    contours=[] if only_hough else json.loads((ROOT/"blueprint"/(key+".json")).read_text())
    lines,base,dist=inputs(gray,contours,sk)
    edits=contacts(lines,dist,sk)
    save(out/"proposals.json",edits)
    doc=ezdxf.readfile(ROOT/"references"/(sheet+".dxf"))
    cad=np.array([[tuple(e.dxf.start)[:2],tuple(e.dxf.end)[:2]] for e in doc.modelspace().query("LINE")])*[1,-1]
    truth,gaps=reference(cad,gray)
    save(out/"reference.json",dict(junctions=[(p.tolist(),s.tolist()) for p,s in truth],gaps=gaps))
    tree=cKDTree([p for p,_ in truth]) if truth else None
    overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    scores={}
    previous=set()
    reference_covered=set()
    diagnostics=[]
    for _,i,tip,j,point,accepted in edits:
        p=np.array(point)
        direction=unit(lines[i,1-tip]-p)
        through=unit(lines[j,1]-lines[j,0])
        seen=evidence(sk,p)
        is_ref=any(norm(q-p)<=2 and agrees(np.array([direction,through,-through]),s) for q,s in truth)
        diagnostics.append(dict(point=point, B=accepted, matches_reference=bool(is_ref), arms=len(seen)))
    save(out/"decisions.json",diagnostics)
    for name in (("Hough","A","B") if only_hough else ("Blueprint","Hough","A","B")):
        vector=lines[:base].copy() if name=="Blueprint" else lines.copy()
        extra=[]
        for _,i,k,j,point,accepted in edits:
            if name in ("Blueprint","Hough") or (name=="B" and not accepted):
                continue
            vector[i,k]=point
            extra.append([point,vector[j,1].copy()])
            vector[j,1]=point
            if name=="A" and not accepted:
                cv2.circle(overlay,tuple(np.rint(point).astype(int)),6,(0,0,255),1)
        if extra:
            vector=np.concatenate((vector,extra))
        target=out/(name+".json")
        save(target,vector.tolist())
        vector=np.array(json.loads(target.read_text())).reshape(-1,2,2)
        nodes=graph_nodes(vector)
        matched=match(nodes,truth)
        covered=covered_reference(cad,vector)
        if name=="Hough":
            previous=matched
            reference_covered=covered
        occupied=np.zeros_like(gray)
        for a,b in vector:
            cv2.line(occupied,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),255,1)
        scores[name]=dict(nodes=len(nodes),match=len(matched),unmatched=len(nodes)-len(matched),
                          missed=len(truth)-len(matched),lost_from_hough=len(previous-matched),
                          covered_reference_lines=len(covered),lost_reference_lines=len(reference_covered-covered),
                          gap_hits=int(np.count_nonzero(pixels(occupied,np.array(gaps)))) if gaps else 0)
    Image.fromarray(overlay[:,:,::-1]).save(out/"A-only.png")
    return dict(sheet=sheet,reference_T=len(truth),protected_gaps=len(gaps),base_edges=base,
                hough=len(lines)-base,proposals=len(edits),B_accepted=sum(e[-1] for e in edits),
                proposed_truth_positions=len({tree.query(e[4])[1] for e in edits if tree and tree.query(e[4])[0]<=2}),
                scores=scores)


if __name__=="__main__":
    sizes=json.loads((ROOT/"sizes.json").read_text())
    result=[run(Path(meta["source"]).stem,key) for key,meta in sizes.items()]
    save(ROOT/"scores.json",result)
    review=["<meta charset=utf-8><title>Проверка Т-стыков</title><h1>Стыки, оставленные только вариантом A</h1>"]
    for row in result:
        sheet=row["sheet"]
        review.append(f"<h2>{html.escape(sheet)}</h2>")
        original=Image.open(ROOT/"pages"/(sheet+".png")).convert("RGB")
        for i,d in enumerate(json.loads((ROOT/sheet/"decisions.json").read_text())):
            if d["B"]:
                continue
            x,y=np.rint(d["point"]).astype(int)
            crop=original.crop((x-20,y-20,x+21,y+21)).resize((164,164),Image.Resampling.NEAREST)
            filename=f"delta-{i}.png"
            crop.save(ROOT/sheet/filename)
            review.append(f"<figure style='display:inline-block'><img src='{sheet}/{filename}'><figcaption>{x}, {y} · ветвей {d['arms']}<br>совпадение с CAD: {d['matches_reference']}</figcaption></figure>")
    (ROOT/"review.html").write_text("\n".join(review),encoding="utf-8")
    print(json.dumps(result,indent=2))
