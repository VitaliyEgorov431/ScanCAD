"""Reconcile ScanCAD's existing line geometry with an independent trace of the residual ink."""
from pathlib import Path
import json

import cv2
import numpy as np
from skimage.morphology import skeletonize


def chains(mask):
    """Split an 8-connected skeleton at junctions, retaining closed loops as well."""
    data = np.pad(mask,1)
    stride=data.shape[1]
    points=set(np.flatnonzero(data).tolist())
    adjacency={}
    for i in points:
        links={i+n for n in (-1,1,-stride,stride) if i+n in points}
        for dx in (-1,1):
            for dy in (-stride,stride):
                if i+dx+dy in points and i+dx not in points and i+dy not in points:
                    links.add(i+dx+dy)
        adjacency[i]=links
    junctions={i for i in adjacency if len(adjacency[i])!=2}
    for first in [*sorted(junctions),*sorted(points-junctions)]:
        while adjacency[first]:
            path=[first]
            i=first
            while adjacency[i]:
                j=min(adjacency[i])
                adjacency[i].remove(j)
                adjacency[j].remove(i)
                path.append(j)
                if j==first or j in junctions:break
                i=j
            if len(path)>=3:
                y,x=np.divmod(path,stride)
                yield np.column_stack((x-1,y-1)).astype(np.int32)


def text_layers(doc,labels):
    """Keep the original strokes for appearance and separate OCR for optional editing."""
    for name,color in (("OCR_TEXT",7),("OCR_CHECK",30)):
        doc.layers.new(name,dxfattribs={"color":color}).off()
    if not labels:return 0,0
    style="TRACE_ARIAL"
    if not doc.styles.has_entry(style):
        doc.styles.new(style,dxfattribs={"font":"arial.ttf"})
    model=doc.modelspace()
    high=low=0
    for rec in labels:
        word=rec["word"]
        if not word:continue
        h=rec["height"]*.90
        stretch=np.clip(rec["width"]/(max(1,len(word))*h*.77),.45,1.8)
        layer="OCR_TEXT" if rec["stable"] else "OCR_CHECK"
        entity=model.add_text(word,dxfattribs={"layer":layer,"style":style,
                            "height":h,"rotation":rec["rotation"],"width":float(stretch)})
        entity.dxf.insert=rec["anchor"]
        if rec["stable"]:high+=1
        else:low+=1
    return high,low


def detail_layer(doc,gray,trace,labels):
    """Score each new polyline by re-rendering it against the original pixels."""
    source=np.ascontiguousarray(gray<180)
    skel=skeletonize(source).astype(np.uint8)
    residual=(skel & (1-cv2.dilate(trace,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))))
    kernel=np.ones((3,3),np.uint8)
    ink=cv2.dilate(source.astype(np.uint8),kernel)
    label_mask=np.zeros_like(gray)
    for rec in labels:
        x,y,X,Y=map(round,rec["box"])
        cv2.rectangle(label_mask,(x-1,y-1),(X+1,Y+1),1,-1)
    doc.layers.new("DETAILS",dxfattribs={"color":7})
    doc.layers.new("LABEL_STROKES",dxfattribs={"color":7})
    ms=doc.modelspace()
    added=np.zeros_like(gray)
    n=letters=arcs=0
    for path in chains(residual):
        closed=np.array_equal(path[0],path[-1])
        approx=cv2.approxPolyDP(path,.72,closed).reshape(-1,2)
        if len(approx)<2 or closed and len(approx)<3:continue
        l,t,w,h=cv2.boundingRect(approx)
        if max(w,h)<3:continue
        local=np.zeros((h,w),np.uint8)
        cv2.polylines(local,[approx-np.array([l,t],np.int32)],closed,1,1)
        used=added[t:t+h,l:l+w]
        evidence=ink[t:t+h,l:l+w]
        if np.count_nonzero(evidence&local)<.97*local.sum():continue
        if np.count_nonzero(local & (1-used))<2:continue
        caption=bool(label_mask[path[:,1],path[:,0]].mean()>=.80)
        layer="LABEL_STROKES" if caption else "DETAILS"
        pts=approx*np.array([1,-1])
        if len(pts)==2:ms.add_line(*pts,dxfattribs={"layer":layer})
        else:ms.add_lwpolyline(pts,close=closed,dxfattribs={"layer":layer})
        used |= local
        n+=1;letters+=int(caption)
    hit=np.count_nonzero(added&ink)
    return dict(detail_entities=n,detail_caption_entities=letters,detail_pixels=int(added.sum()),
                detail_source_support=hit/max(1,int(added.sum())),detail_cad_arcs=arcs)
