"""Rebuild frozen Mask R-CNN outputs. This module has no annotation input."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import zipfile

import cv2
import ezdxf
import numpy as np
import shapely
from shapely import STRtree,box,union_all

cv2.setNumThreads(1)
SCALES=["r0_896","r0_1280","r0_1600","r0_2048","r0_2560"]
ROTATIONS=["r0_1600","r90_1600","r180_1600","r270_1600"]
FULL=SCALES+ROTATIONS[1:]
TILED=["tile2","tile3"]
FUSIONS={"rot":ROTATIONS,"scale":SCALES,"full":FULL,"mixed":FULL+TILED}
MODES=[mode+suffix for mode in FULL+TILED for suffix in ("","_split")]+[m+"_"+name for name in FUSIONS for m in ("nms","support")]
MIN_SCORE=.75

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def polygons(shape):
    if shape.is_empty:
        return []
    if shape.geom_type=="Polygon":
        return [shape] if shape.area>0 else []
    return [p for child in getattr(shape,"geoms",()) for p in polygons(child)]

def geometry(rings):
    # Same filled patches and half-pixel edges as make_inputs.geometry. Merge
    # consecutive identical row spans before taking their exact geometric union.
    pts=np.concatenate(rings).astype(np.int32)
    x,y,w,h=cv2.boundingRect(pts)
    patch=np.zeros((h,w),np.uint8)
    contours=[np.asarray(r,np.int32)-np.array([x,y],np.int32) for r in rings]
    cv2.drawContours(patch,contours,-1,1,-1)
    delta=np.diff(np.pad(patch.astype(np.int8),((0,0),(1,1))),axis=1)
    yy,l=np.nonzero(delta==1)
    _,r=np.nonzero(delta==-1)
    assert len(yy)>0
    split=np.flatnonzero((np.diff(yy)!=1)|(np.diff(l)!=0)|(np.diff(r)!=0))+1
    start=np.r_[0,split]
    stop=np.r_[split-1,len(yy)-1]
    shape=union_all(box(l[start]+x-.5,yy[start]+y-.5,r[start]+x-.5,yy[stop]+y+.5)).simplify(0)
    assert abs(shape.area-int(patch.sum()))<1e-8
    return shape

@dataclass(frozen=True)
class Proposal:
    source:str
    score:float
    shape:object

def split(rows):
    return [Proposal(d.source,d.score,p) for d in rows for p in polygons(d.shape)]

def assemble(data):
    w,h=data["size"]
    groups={k:[] for k in FULL+TILED}
    timing={k:0. for k in groups}
    expected=FULL+[f"tile{n}_{x}_{y}" for n in (2,3) for y in range(n) for x in range(n)]
    assert [r["name"] for r in data["results"]]==expected
    for row in data["results"]:
        name=row["name"]
        width,height=row["size"]
        left,top=row["offset"]
        tiled=name.startswith("tile")
        key=name.split("_")[0] if tiled else name
        timing[key]+=row["seconds"]
        if tiled:
            count,tx,ty=map(int,[key[-1],*name.split("_")[1:]])
            assert (left,top)==(max(0,round((tx-.19)*w/count)),max(0,round((ty-.19)*h/count)))
            assert (left+width,top+height)==(min(w,round((tx+1.19)*w/count)),min(h,round((ty+1.19)*h/count)))
        else:
            assert (left,top)==(0,0)
            assert (width,height)==((h,w) if name.startswith(("r90_","r270_")) else (w,h))
            width,height=w,h
        for wall in row["walls"]:
            if wall["score"]<MIN_SCORE or not wall["parts"]:continue
            shape=union_all([geometry(part) for part in wall["parts"]])
            l,t,r,b=shape.bounds
            assert l>=left-.5 and t>=top-.5 and r<=left+width-.5 and b<=top+height-.5,(data["sheet"],name,shape.bounds)
            if tiled:
                c=shape.centroid
                cx=min(count-1,int((c.x+.5)*count/w))
                cy=min(count-1,int((c.y+.5)*count/h))
                if (cx,cy)!=(tx,ty):continue
            groups[key].append(Proposal(key,float(wall["score"]),shape))
    return groups,timing

def overlaps(items):
    shapes=np.array([item.shape for item in items],dtype=object)
    n=len(shapes)
    iou=np.zeros((n,n),dtype=float)
    conflict=np.zeros((n,n),dtype=bool)
    if n:
        area=shapely.area(shapes)
        i,j=STRtree(shapes).query(shapes)
        relevant=i<j
        i,j=i[relevant],j[relevant]
        both=shapely.area(shapely.intersection(shapes[i],shapes[j]))
        value=both/(area[i]+area[j]-both)
        dup=(value>=.50)|(both>=.80*np.minimum(area[i],area[j]))
        iou[i,j]=value
        iou[j,i]=value
        conflict[i,j]=dup
        conflict[j,i]=dup
    return iou,conflict

def combine(items,keys,iou,conflict):
    valid=[i for i,d in enumerate(items) if d.source in keys]
    def select(order):
        used=np.zeros(len(items),dtype=bool)
        selected=[]
        for i in order:
            if used[i]:continue
            selected.append(items[i])
            used|=conflict[i]
        return selected
    plain=select(sorted(valid,key=lambda i:-items[i].score))
    votes=[]
    for i in valid:
        per_mode={}
        for j in np.flatnonzero(iou[i]>=.5):
            mode=items[j].source
            if mode not in keys or mode==items[i].source:continue
            per_mode[mode]=max(per_mode.get(mode,0.),iou[i,j])
        if per_mode:
            votes.append((-len(per_mode),-sum(per_mode.values()),-items[i].score,i))
    consensus=select([r[-1] for r in sorted(votes)])
    return plain,consensus

def variants(data):
    input_groups,timing=assemble(data)
    all_objects=[]
    for name,rows in input_groups.items():
        parts=split(rows)
        all_objects.extend(parts)
        yield name,rows,timing[name]
        yield name+"_split",parts,timing[name]
    iou,conflict=overlaps(all_objects)
    for label,keys in FUSIONS.items():
        seconds=sum(timing[k] for k in keys)
        nms,consensus=combine(all_objects,keys,iou,conflict)
        yield "nms_"+label,nms,seconds
        yield "support_"+label,consensus,seconds

def export(groups,path,h):
    doc=ezdxf.new("R2010")
    doc.units=0
    doc.appids.new("WALLPART")
    doc.appids.new("MASK_SOURCE")
    for layer in ("WALLS","VOID"):doc.layers.new(layer)
    for i,d in enumerate(groups,1):
        block=doc.blocks.new(f"WALL_{i:04d}")
        for j,g in enumerate(polygons(d.shape)):
            for role,ring in [("WALLS",g.exterior),*(("VOID",q) for q in g.interiors)]:
                e=block.add_lwpolyline([(a,h-v) for a,v in list(ring.coords)[:-1]],close=True,dxfattribs={"layer":role})
                e.set_xdata("WALLPART",[(1071,j)])
        ref=doc.modelspace().add_blockref(block.name,(0,0),dxfattribs={"layer":"WALLS"})
        ref.set_xdata("MASK_SOURCE",[(1000,d.source),(1040,d.score)])
    path.parent.mkdir(parents=True,exist_ok=True)
    doc.saveas(path)
