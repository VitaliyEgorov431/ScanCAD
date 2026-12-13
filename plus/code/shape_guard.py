"""Screen the decomposition into wall objects after the independent ink-density guard."""
from functools import partial
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import cv2
import numpy as np
import geometry
import convert
import solid_guard

POLICIES=("baseline","gate","trim","shape","safe_trim")


def fragmented(shapes,side,prior_count):
    """Compare object count with the scale of the model prediction, and inspect small pieces."""
    micro=0
    for p in shapes:
        x,y,X,Y=p.bounds
        span=max(X-x,Y-y)
        compactness=p.area/max(1.,(X-x)*(Y-y))
        if span<.032*side or p.area<(.006*side)**2 or (compactness<.40 and span<.056*side):
            micro+=1
    rate=micro/max(1,len(shapes))
    disproportion=len(shapes)>max(58,2*prior_count)
    excessive=len(shapes)>max(120,3*prior_count)
    reject=excessive or (disproportion and rate>.32)
    return bool(reject),int(micro),float(rate)


def variants(gray,mask,cubi,strategy="cut",*,wall_probability=None):
    """Produce all alternatives from identical model inputs in one pass."""
    signal,near,union=solid_guard.assess(gray,mask,cubi)
    base=geometry.generate(gray,mask,cubi,strategy)
    objects,parents,info=base
    use_fill=info["filled"] and info["fit_ink_iou"]>info["base_ink_iou"]+.01
    cache=[]
    def contour():
        if not cache:cache.append(solid_guard.contour_only(gray,mask,cubi,strategy,signal["guard_radius_p95"]))
        return cache[0]
    gate=base
    if signal["guard_initial_fill"] and not signal["guard_accept"]:gate=contour()
    trim=gate
    shape=gate
    safe=gate
    signal.update(proposed=len(objects),initial_material=bool(use_fill))
    if use_fill and signal["guard_accept"] and signal["guard_models"]:
        prior_count=max(len(mask),len(cubi))
        rejected,micro,rate=fragmented(objects,max(gray.shape),prior_count)
        kept,names,loss=solid_guard.trim(objects,parents,near,union,wall_probability)
        remains,small,fraction=fragmented(kept,max(gray.shape),prior_count)
        signal.update(prior_count=prior_count,micro=micro,micro_fraction=rate,shape_rejected=rejected,
                   after_trim=len(kept),discarded_fraction=loss,after_trim_micro=small,
                   after_trim_micro_fraction=fraction,trim_rejected=remains)
        if rejected:shape=contour()
        if kept and loss<.52:trim=(kept,names,info)
        else:trim=contour()
        safe=contour() if remains else trim
    choices={}
    for name,val in zip(POLICIES,(base,gate,trim,shape,safe),strict=True):
        diag={**val[2],**signal,"guard_policy":name}
        diag["using_solid"]=bool(diag["filled"] and diag["fit_ink_iou"]>diag["base_ink_iou"]+.01)
        choices[name]=(val[0],val[1],diag)
    return choices


def generate(gray,mask,cubi,strategy="full",*,policy="shape",wall_probability=None):
    return variants(gray,mask,cubi,strategy,wall_probability=wall_probability)[policy]


def make_complete(path,gray,trace_dxf,mask_dxf=None,cubi_dxf=None,labels=None,strategy="energy",
                  *,policy="shape",wall_probability=None,post_fit=None):
    if policy not in POLICIES:raise ValueError(policy)
    if strategy not in ("auto","energy","original","cut","full","fit"):raise ValueError(strategy)
    spec=spec_from_file_location("_scan_shape_guarded_v5",Path(convert.__file__))
    local=module_from_spec(spec)
    spec.loader.exec_module(local)
    local.generate=partial(generate,policy=policy,wall_probability=wall_probability)
    return local.make_complete(Path(path),gray,trace_dxf,mask_dxf,cubi_dxf,labels,strategy,post_fit=post_fit)
