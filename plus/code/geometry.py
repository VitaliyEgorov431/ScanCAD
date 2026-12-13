"""Reconstruct wall polygons in source-pixel coordinates. No labels are read here."""
from dataclasses import dataclass
from itertools import chain
from math import hypot

import cv2
import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon
from shapely.ops import unary_union


def polygons(shape):
    if shape.is_empty:
        return []
    if shape.geom_type == "Polygon":
        return [shape] if shape.area > 1e-6 else []
    return [p for child in getattr(shape, "geoms", ()) for p in polygons(child)]


def clean(points):
    return unary_union(polygons(make_valid(Polygon(points))))


def poly_mask(shapes, size, offset=(0, 0)):
    """Render a union, including multipart walls and nested empty rings."""
    width, height = size
    result = np.zeros((height, width), np.uint8)
    for shape in shapes:
        for part in polygons(shape):
            rings = [np.rint(np.asarray(r.coords) - offset).astype(np.int32)
                     for r in (part.exterior, *part.interiors)]
            x, y, w, h = cv2.boundingRect(rings[0])
            l, t, r, b = max(0, x), max(0, y), min(width, x+w), min(height, y+h)
            if l >= r or t >= b:
                continue
            temp = np.zeros((b-t, r-l), np.uint8)
            cv2.fillPoly(temp, [rings[0]], 1, offset=(-l, -t))
            for ring in rings[1:]:
                cv2.fillPoly(temp, [ring], 0, offset=(-l, -t))
            result[t:b, l:r] |= temp
    return result


def wall_masks(gray, hints):
    """Separate thick, nearly black structural material from thin drafting marks."""
    side = max(gray.shape)
    ink = np.uint8(gray <= 160)
    # Quantiles refer to the half-width of strokes, not the area of white background.
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    quantile = float(np.percentile(dist[ink > 0], 95)) if ink.any() else 0
    width = max(3, 2 * int(round(side * 0.00055)) + 1)
    solid_style = quantile >= max(5.0, .0028 * side)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    hint = poly_mask(hints, (gray.shape[1], gray.shape[0]))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(thick)
    areas = np.bincount(labels.ravel(), weights=hint.ravel(), minlength=count)
    keep = np.zeros(count, np.uint8)
    for i, (_, _, w, h, area) in enumerate(stats[1:], 1):
        long = max(w, h)
        # Isolated short segments are kept only with independent semantic support.
        has_hint = areas[i] >= area * .22
        if (long >= .025 * side and area >= width * .017 * side) or (
                has_hint and long >= .005 * side and area >= width * width * 2):
            keep[i] = 1
    return keep[labels], solid_style, quantile


def rotations(m):
    """Read dominant directions on the sheet, in addition to horizontal and vertical."""
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    minlen = max(20, round(max(m.shape) * .026))
    lines = cv2.HoughLinesP(edge, 1, np.pi/360, threshold=max(20, minlen//2),
                            minLineLength=minlen, maxLineGap=3)
    yield 0.0
    if lines is None:
        return
    v = lines.reshape(-1, 4)
    dx, dy = v[:, 2]-v[:, 0], v[:, 3]-v[:, 1]
    angles = np.degrees(np.arctan2(dy, dx)) % 90
    levels = np.bincount(np.rint(angles).astype(int) % 90, weights=np.hypot(dx, dy), minlength=90)
    selected = [0]
    for i in np.argsort(-levels):
        if levels[i] < .11*max(m.shape) or len(selected) >= 5:
            break
        if min(min(abs(i - j), 90 - abs(i-j)) for j in selected) >= 4:
            selected.append(i)
            yield float(i)


@dataclass
class Strip:
    poly: Polygon
    ink_ratio: float
    slenderness: float


def detect_runs(a, min_width):
    """Consecutive scan lines with similar spans define a candidate wall.

    At junctions a perpendicular strip can temporarily swallow the span. Grow
    the surviving section back through the junction while its ink is continuous.
    """
    a = np.ascontiguousarray(a)
    height, width = a.shape
    delta = np.diff(np.pad(a.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    x, start = np.nonzero((delta == 1).T)
    x1, stop = np.nonzero((delta == -1).T)
    assert np.array_equal(x, x1)
    valid = (stop - start >= min_width) & (stop - start <= max(height, width)*.032)
    events = zip(x[valid].tolist(), start[valid].tolist(), stop[valid].tolist())
    active = []
    finished = []
    prev_x = -2
    for pos, top, bottom in events:
        if pos != prev_x:
            finished.extend(r for r in active if r[1] < pos-1)
            active = [r for r in active if r[1] >= pos-1]
            prev_x = pos
        for r in active:
            if r[1] == pos:
                continue
            if abs(r[2]-top) <= 2 and abs(r[3]-bottom) <= 2:
                r[1] = pos
                r[4].append(top)
                r[5].append(bottom)
                break
        else:
            active.append([pos,pos,top,bottom,[top],[bottom]])
    finished.extend(active)
    for start_x,end_x,_,_,tops,bottoms in finished:
        if end_x - start_x + 1 < 3*min_width:
            continue
        top, bottom = round(np.median(tops)), round(np.median(bottoms))
        thickness = bottom - top
        if end_x-start_x+1 < max(3*min_width, .52*thickness):
            continue
        support = a[top:bottom].mean(axis=0) >= .78
        gaps = np.flatnonzero(~support[:start_x])
        left = gaps[-1]+1 if len(gaps) else 0
        gaps = np.flatnonzero(~support[end_x+1:])
        right = end_x+1+gaps[0] if len(gaps) else width
        if right-left < max(3.2*min_width, thickness*.86):
            continue
        ratio = float(a[top:bottom, left:right].mean())
        if ratio >= .9:
            yield np.array([[left,top],[right-1,top],[right-1,bottom-1],[left,bottom-1]], dtype=float), ratio, (right-left)/thickness


def detect_rectangles(mask):
    h,w=mask.shape
    min_width=max(3, round(max(h,w)*.0013))
    rects=[]
    for deg in rotations(mask):
        origin = np.array([w/2,h/2])
        mat=cv2.getRotationMatrix2D(tuple(origin),deg,1.)
        dim = np.ceil(abs(mat[:,:2]) @ [w,h]).astype(int)
        mat[:,2] += dim/2-origin
        inv=cv2.invertAffineTransform(mat)
        rotated=cv2.warpAffine(mask,mat,tuple(dim),flags=cv2.INTER_NEAREST) if deg else mask
        for vertical in [False,True]:
            axis_mask=rotated.T if vertical else rotated
            for pts,ratio,aspect in detect_runs(axis_mask,min_width):
                if vertical:
                    pts=pts[:,::-1]
                rects.append(Strip(Polygon(pts@inv[:,:2].T+inv[:,2]),ratio,aspect))
    ranked=sorted(rects,key=lambda s:-(s.poly.area * s.ink_ratio * min(1.,s.slenderness/1.6)))
    accepted=[]
    covered=np.zeros_like(mask)
    for item in ranked:
        p=item.poly
        x,y,X,Y=cv2.boundingRect(np.float32(p.exterior.coords))
        l,t=max(0,x),max(0,y)
        r,b=min(w,x+X),min(h,y+Y)
        if r<=l or b<=t:
            continue
        m=poly_mask([p],(r-l,b-t),(l,t))
        existing=covered[t:b,l:r]
        if (m & existing).sum()>.72*m.sum():
            continue
        accepted.append(p)
        existing |= m
    return accepted,covered


def residual_parts(mask, already):
    """Retain substantial curves and short posts missed by the straight-wall fit."""
    remaining = mask & (1-already)
    contours, hierarchy = cv2.findContours(remaining,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    minimum=max(18,.005*max(mask.shape))
    items=[]
    for i,c in enumerate(contours):
        if hierarchy[0,i,3]!=-1 or cv2.contourArea(c)<minimum**2*.45:
            continue
        outer=cv2.approxPolyDP(c,1.0,True).reshape(-1,2)
        if len(outer)<3:
            continue
        holes=[]
        for j in np.flatnonzero(hierarchy[0,:,3]==i):
            ring=cv2.approxPolyDP(contours[j],1.0,True).reshape(-1,2)
            if len(ring)>=3:holes.append(ring)
        items.extend(polygons(make_valid(Polygon(outer,holes))))
    return items


def simple_parts(walls):
    """One connected piece per item. Keep the parent grouping in the returned mapping."""
    result=[]
    for i,g in enumerate(walls):
        for p in polygons(g):
            if p.area<=2:
                continue
            reduced=p.simplify(1., preserve_topology=True)
            result.append((i,reduced if reduced.area>=.96*p.area and reduced.area<=1.04*p.area else p))
    return result


def add_supported(base, supplement, image):
    """Add an independent proposal only when both sides agree with the source ink."""
    h,w=image.shape
    occupied=poly_mask(base,(w,h))
    ink=np.uint8(image<180)
    support=cv2.dilate(ink,np.ones((5,5),np.uint8))
    kept=[]
    for i,p in sorted(supplement,key=lambda item:-item[1].area):
        rect=p.minimum_rotated_rectangle
        coords=np.asarray(rect.exterior.coords)
        edges=sorted(zip(coords,coords[1:]),key=lambda e:-np.linalg.norm(e[0]-e[1]))
        length=np.linalg.norm(edges[0][0]-edges[0][1])
        thickness=np.linalg.norm(edges[-1][0]-edges[-1][1])
        if length<max(3*thickness,20) or p.area<.7*rect.area:
            continue
        l,t,r,b=p.bounds
        l,t=max(0,int(l)),max(0,int(t));r,b=min(w,int(r)+2),min(h,int(b)+2)
        if r<=l or b<=t:
            continue
        candidate=poly_mask([p],(r-l,b-t),(l,t))
        partial=occupied[t:b,l:r]
        if (partial&candidate).sum()>.23*candidate.sum():
            continue
        scores=[]
        for y,z in edges[:2]:
            sample=np.rint(np.linspace(y,z,max(10,int(length)))).astype(int)
            scores.append(support[sample[:,1].clip(0,h-1),sample[:,0].clip(0,w-1)].mean())
        if min(scores)>=.78:
            kept.append((i,p));partial |= candidate
    return kept


def generate(gray, mask, cubi, strategy="full"):
    hints = [*mask,*cubi]
    solid,filled,radius=wall_masks(gray,hints)
    parts=simple_parts(mask)
    # When CubiCasa is the sole model, evaluate its native geometry directly.
    supplemental=add_supported([p for i,p in parts],simple_parts(cubi),gray) if mask else simple_parts(cubi)
    plain=[p for _,p in parts]+[p for _,p in supplemental]
    groups=[f"M{i+1}" for i,_ in parts]+[f"C{i+1}" for i,_ in supplemental]
    diag=dict(radius_p95=radius,filled=bool(filled),supplemental=len(supplemental))
    if filled:
        rects,coverage=detect_rectangles(solid)
        extra=residual_parts(solid,coverage)
        physical=rects+extra
        def agreement(items):
            actual=poly_mask(items,(gray.shape[1],gray.shape[0]))
            return float((actual&solid).sum()/max(1,(actual|solid).sum()))
        diag.update(boxes=len(rects),curved=len(extra),base_ink_iou=agreement(plain),fit_ink_iou=agreement(physical))
        if diag["fit_ink_iou"]>diag["base_ink_iou"]+.01:
            return physical,[f"R{i+1}" for i in range(len(physical))],diag
    if strategy=="original":
        return plain,groups,diag
    from ribbons import raster_cut,outline_candidates,fit_to_scan,recover_pairs
    pairs=outline_candidates(gray, rotations) if strategy!="cut" else []
    selected=[]
    refs=[]
    nsplit=0
    replacements=0
    for wall,parent in zip(plain,groups):
        pieces=raster_cut(wall,gray)
        nsplit+=len(pieces)-1
        for part in pieces:
            better=fit_to_scan(part,gray,pairs) if strategy!="cut" else part
            replacements+=int(not better.equals(part))
            selected.append(better)
            refs.append(parent)
    if strategy=="full":
        added=recover_pairs(pairs,selected,gray,spatial_hints=bool(selected))
        selected.extend(added)
        refs.extend(f"H{i+1}" for i in range(len(added)))
        diag["inferred_pairs"]=len(added)
    diag.update(face_candidates=len(pairs),split_pieces=nsplit,fit_changes=replacements)
    return selected,refs,diag
