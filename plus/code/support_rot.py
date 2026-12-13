"""Use four Mask R-CNN orientations as a wall prior for the ScanCAD converter."""
from pathlib import Path
import argparse
import json
import sys
import zipfile

from mask_predict import (ROTATIONS,MIN_SCORE,Proposal,combine,geometry,overlaps,split,export,union_all)

WEIGHT_SHA256="67f13084b126f668e9eaf16f5c41aac0302bc726e626bb37c813d18c1bd75248"

def fuse(data):
    """Return component-level proposals in original image coordinates, y pointing down."""
    w,h=data["size"]
    passes={r["name"]:r for r in data["results"] if r["name"] in ROTATIONS}
    components=[]
    for mode in ROTATIONS:
        if mode not in passes:raise ValueError(f"Missing prediction {mode}")
        row=passes[mode]
        size=(h,w) if mode in ("r90_1600","r270_1600") else (w,h)
        if tuple(row["size"])!=size or tuple(row["offset"])!=(0,0):
            raise ValueError(f"Invalid frame for {mode}")
        groups=[]
        for item in row["walls"]:
            if item["score"]<MIN_SCORE or not item["parts"]:continue
            shape=union_all([geometry(part) for part in item["parts"]])
            l,t,r,b=shape.bounds
            if l<-.5 or t<-.5 or r>w-.5 or b>h-.5:
                raise ValueError(f"Prediction outside source frame in {mode}")
            groups.append(Proposal(mode,float(item["score"]),shape))
        components.extend(split(groups))
    iou,conflict=overlaps(components)
    _,supported=combine(components,ROTATIONS,iou,conflict)
    return supported

def save(data,path):
    """Write a wall-only DXF to pass to convert.py --mask. Existing files are preserved."""
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    proposals=fuse(data)
    export(proposals,path,int(data["size"][1]))
    return len(proposals)
