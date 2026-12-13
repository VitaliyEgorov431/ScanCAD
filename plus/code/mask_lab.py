"""Inference on originals plus fixed orthogonal rotations, tiles and scales. No annotations."""
import argparse, csv, io, json, time, zipfile
from pathlib import Path
import cv2
import torch
import numpy as np
from PIL import Image
import model_inst as m

def detect(model,im,side,lower=.35):
    a=np.asarray(im)
    if max(im.size)!=side:
        dims=tuple(round(v*side/max(im.size)) for v in im.size)
        a=np.array(im.resize(dims,Image.Resampling.LANCZOS))
    tensor=torch.as_tensor(a.copy()).permute(2,0,1).float()/255
    result,_=m.detect(model,tensor,im.size,lower)
    return result

def cases(im):
    w,h=im.size
    for angle in (0,90,180,270):
        tile=im.rotate(angle,expand=True)
        for side in ((896,1280,1600,2048,2560) if not angle else (1600,)):
            yield f"r{angle}_{side}",tile,angle,(0,0),side
    for count in (2,3):
        for y in range(count):
            for x in range(count):
                margin=.19
                l=max(0,round((x-margin)*w/count))
                r=min(w,round((x+1+margin)*w/count))
                t=max(0,round((y-margin)*h/count))
                b=min(h,round((y+1+margin)*h/count))
                yield f"tile{count}_{x}_{y}",im.crop((l,t,r,b)),0,(l,t),896

def parts(roi,box,score,angle,offset,size):
    x,y,r,b=box;w,h=size
    source=np.rot90(roi,-angle//90).copy().astype(np.uint8)
    xy={0:(x,y),90:(w-b,x),180:(w-r,h-b),270:(y,h-r)}[angle]
    shift=np.array(xy)+np.array(offset)
    contours,tree=cv2.findContours(source,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    rings=[]
    if tree is not None:
        for i,c in enumerate(contours):
            if tree[0,i,3]!=-1 or cv2.contourArea(c)<3:continue
            indices=[i]+list(np.flatnonzero(tree[0,:,3]==i))
            rings.append([(contours[k].reshape(-1,2)+shift).tolist() for k in indices if len(contours[k])>=3])
    return dict(score=score,parts=rings)
