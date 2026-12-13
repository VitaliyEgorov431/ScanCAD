"""Inference-only selection between solid and outline reconstruction for the v5 converter.

Put this file beside convert.py and call make_complete with the same arguments.
The optional policy "trim" also removes unsupported short components.  No annotation,
sheet identifier or archive is used.  Both policies leave the original trace intact.
"""
from functools import partial
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path

import cv2
import numpy as np

import geometry
import convert
from ribbons import raster_cut,outline_candidates,fit_to_scan,recover_pairs


def fraction(region,support):
    return int(np.count_nonzero(region&support))/max(1,int(np.count_nonzero(region)))


def assess(gray,mask,cubi):
    """Require the proposed material to be dark where independent wall hints agree."""
    h,w=gray.shape
    side=max(gray.shape)
    dark,old,radius=geometry.wall_masks(gray,mask+cubi)
    result=dict(guard_initial_fill=bool(old),guard_radius_p95=float(radius),guard_accept=bool(old))
    if not old:
        result["guard_reason"]="initial_outline"
        return result,None,None
    a=geometry.poly_mask(mask,(w,h))
    b=geometry.poly_mask(cubi,(w,h))
    both=a&b
    union=a|b
    count,labels,components,_=cv2.connectedComponentsWithStats(dark,connectivity=8)
    lengths=np.max(components[1:,2:4],axis=1)
    small=lengths<.032*side
    tiny=int(small.sum())
    mass=max(1,int(np.count_nonzero(dark)))
    small_fraction=float(components[1:,4][small].sum()/mass)
    radius=max(1,round(.0011*side))
    near=cv2.dilate(union,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
    model_mass=np.count_nonzero(union)
    enough=model_mass>.00075*side*side
    independent=np.count_nonzero(both)>.14*model_mass
    # A model that did not produce any non-empty geometry is excluded explicitly.
    support=[fraction(p,dark) for p in (a,b) if p.any()]
    joint=fraction(both if independent else union,dark)
    density=.6*joint+.4*(sum(support)/max(1,len(support)))
    overlap=fraction(dark,near)
    clutter=tiny>max(48,1.8*max(len(mask),len(cubi))) and small_fraction>.07
    result.update(guard_components=int(count-1),guard_small=tiny,guard_small_fraction=small_fraction,
          guard_coverage=float(mass/(w*h)),guard_density=float(density),guard_dark_on_intersection=float(joint),
          guard_dark_mask=fraction(a,dark),guard_dark_cubi=fraction(b,dark),
          guard_supported_ink=float(overlap),guard_models=bool(enough))
    reasons=[]
    if clutter:reasons.append("fragmentation")
    if enough:
        if density<.66:reasons.append("wall_interiors_are_light")
        if overlap<.48:reasons.append("unexplained_dark_area")
    else:
        # With no meaningful mask, only reject a fragmented sheet whose ink is
        # not dominated by structural runs. Diagonal continuous walls are retained.
        largest=float(components[1:,4].max(initial=0)/mass)
        if largest<.10 and small_fraction>.26:reasons.append("scattered_ink")
    result.update(guard_accept=not reasons,guard_reason="+".join(reasons) or "solid_confirmed")
    return result,near,union


def contour_only(gray,mask,cubi,strategy,radius):
    """The contour branch of geometry.generate, without the global fill decision."""
    parts=geometry.simple_parts(mask)
    extra=geometry.add_supported([p for _,p in parts],geometry.simple_parts(cubi),gray) if mask else geometry.simple_parts(cubi)
    candidates=[(p,f"M{i+1}") for i,p in parts]+[(p,f"C{i+1}") for i,p in extra]
    info=dict(filled=False,radius_p95=float(radius),supplemental=len(extra))
    if strategy=="original":
        return [p for p,parent in candidates],[parent for p,parent in candidates],info
    pairs=outline_candidates(gray,geometry.rotations) if strategy!="cut" else []
    shapes=[];parents=[];cuts=changes=0
    for wall,parent in candidates:
        pieces=raster_cut(wall,gray)
        cuts+=len(pieces)-1
        for piece in pieces:
            proposal=fit_to_scan(piece,gray,pairs) if strategy!="cut" else piece
            changes+=int(not proposal.equals(piece))
            shapes.append(proposal);parents.append(parent)
    if strategy=="full":
        extra=recover_pairs(pairs,shapes,gray,spatial_hints=bool(shapes))
        shapes.extend(extra);parents.extend(f"H{i+1}" for i in range(len(extra)))
        info["inferred_pairs"]=len(extra)
    info.update(face_candidates=len(pairs),split_pieces=cuts,fit_changes=changes)
    return shapes,parents,info


def trim(shapes,parents,near,union,wall_probability):
    """Keep complete members. Never crop an individual wall to the model's boundaries."""
    h,w=near.shape
    side=max(h,w)
    probability=None
    if wall_probability is not None:
        probability=cv2.resize(np.asarray(wall_probability,dtype=np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
        if probability.max(initial=0)>1.:probability/=255.
    kept=[];labels=[];lost_area=0.
    for p,label in zip(shapes,parents,strict=True):
        x,y,X,Y=p.bounds
        l,t=max(0,int(x)),max(0,int(y));r,b=min(w,int(X)+2),min(h,int(Y)+2)
        if r<=l or b<=t:
            lost_area+=p.area
            continue
        footprint=geometry.poly_mask([p],(r-l,b-t),(l,t))
        coverage=fraction(footprint,near[t:b,l:r])
        exact=fraction(footprint,union[t:b,l:r])
        prob=0.
        if probability is not None:
            prob=float((probability[t:b,l:r]*footprint).sum()/max(1,int(footprint.sum())))
        extended=max(X-x,Y-y)>.085*side
        # Protect a long run that reaches at least part of the predicted structure.
        if (coverage>=.48 and exact>=.15) or (coverage>=.21 and prob>=.31) or prob>=.62 or (
                extended and (coverage>=.15 or prob>=.21)):
            kept.append(p);labels.append(label)
        else:lost_area+=p.area
    return kept,labels,lost_area/max(1.,sum(p.area for p in shapes))


def generate(gray,mask,cubi,strategy="full",*,policy="gate",wall_probability=None):
    if policy not in ("gate","trim"):raise ValueError("Expected gate or trim")
    signal,near,union=assess(gray,mask,cubi)
    signal.update(guard_policy=policy,guard_trimmed=0,guard_trim_fraction=0.)
    if signal["guard_initial_fill"] and not signal["guard_accept"]:
        proposals,parents,info=contour_only(gray,mask,cubi,strategy,signal["guard_radius_p95"])
    else:
        proposals,parents,info=geometry.generate(gray,mask,cubi,strategy)
        active=bool(info["filled"] and info["fit_ink_iou"]>info["base_ink_iou"]+.01)
        if policy=="trim" and active and signal.get("guard_models",False):
            kept,names,loss=trim(proposals,parents,near,union,wall_probability)
            signal["guard_trim_fraction"]=float(loss)
            if kept and loss<.52:
                signal["guard_trimmed"]=len(proposals)-len(kept)
                proposals,parents=kept,names
            else:
                # A mass deletion is not reliable. Use the independent contour proposal.
                proposals,parents,info=contour_only(gray,mask,cubi,strategy,signal["guard_radius_p95"])
                signal.update(guard_accept=False,guard_reason="excessive_trim")
    info.update(signal)
    return proposals,parents,info


def make_complete(path,gray,trace_dxf,mask_dxf=None,cubi_dxf=None,labels=None,strategy="energy",
                  *,policy="gate",wall_probability=None):
    """A drop-in adapter for the frozen v5 module; original modules are never overwritten."""
    if strategy not in ("auto","energy","original","cut","full","fit"):
        raise ValueError("This adapter targets the frozen v5 pipeline, use strategy='energy'")
    # A separate module instance keeps all original functions and their bindings
    # untouched, including when several documents run concurrently.
    spec=spec_from_file_location("_scan_guarded_v5",Path(convert.__file__))
    local=module_from_spec(spec)
    spec.loader.exec_module(local)
    local.generate=partial(generate,policy=policy,wall_probability=wall_probability)
    return local.make_complete(Path(path),gray,trace_dxf,mask_dxf,cubi_dxf,labels,strategy)
