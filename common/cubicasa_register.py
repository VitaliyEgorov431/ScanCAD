"""Fit Floor-1 SVG wall boundaries to F1_scaled; independently check reserved walls."""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

ROOT = Path(__file__).parent / "output" / "cubicasa-primitives"
IDENTITY = np.eye(3)


def matrix(element):
    value = element.get("transform")
    if not value:
        return IDENTITY
    if not value.startswith("matrix("):
        raise ValueError(f"unsupported transform: {value}")
    a,b,c,d,e,f = map(float, re.split(r"[, ]+", value[7:-1].strip()))
    return np.array([[a,c,e],[b,d,f],[0,0,1]])


def wall_samples(path):
    root = ET.parse(path).getroot()
    parents = {child:parent for parent in root.iter() for child in parent}
    floors = [e for e in root.iter() if {"Floor-1","Floorplan"} <= set(e.get("class","").split())]
    if len(floors) != 1:
        raise ValueError("Floor-1 is not unique")
    def polygon(group):
        elem = group.find("{*}polygon")
        chain = []
        current = elem
        while current is not None:
            chain.append(matrix(current))
            current = parents.get(current)
        coordinates = np.fromstring(elem.get("points").replace(","," "), sep=" ").reshape(-1,2)
        return (np.c_[coordinates,np.ones(len(coordinates))] @ np.linalg.multi_dot(chain[::-1]).T)[:,:2]
    openings = [polygon(g) for g in floors[0].iter() if g.get("id") in ("Door","Window") and g.find("{*}polygon") is not None]
    groups = []
    for wall in floors[0].iter():
        if wall.get("id") != "Wall" or wall.find("{*}polygon") is None:
            continue
        points = polygon(wall)
        samples = []
        for a,b in zip(points,np.roll(points,1,axis=0)):
            length = np.linalg.norm(b-a)
            if length > 20:
                samples.extend(np.linspace(a,b,int(length/4)+1)[2:-2])
        if not samples:
            continue
        samples = np.asarray(samples)
        for opening in openings:
            inside = np.all((samples>=opening.min(0)-5)&(samples<=opening.max(0)+5),axis=1)
            samples = samples[~inside]
        if len(samples) >= 5:
            groups.append(samples)
    if len(groups) < 6:
        raise ValueError("too few distinct reference walls")
    return np.vstack([v for i,v in enumerate(groups) if i%4]),np.vstack(groups[::4]),len(groups)


def fit(folder):
    train,test,count = wall_samples(folder/"model.svg")
    gray = cv2.imdecode(np.fromfile(folder/"scan.png",np.uint8),cv2.IMREAD_GRAYSCALE)
    edges = cv2.Canny(gray,40,120)
    distance = cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    coarse = .25
    support = cv2.resize(np.exp(-np.minimum(distance,20)/5),None,fx=coarse,fy=coarse,interpolation=cv2.INTER_AREA)
    best = None
    for scale in np.unique(np.r_[np.arange(.65,1.56,.04),1.0]):
        points = np.rint(train*scale*coarse).astype(int)
        lo = points.min(0)
        w,h = points.max(0)-lo+1
        if h>support.shape[0] or w>support.shape[1]:
            continue
        tpl = np.zeros((h,w),np.float32)
        tpl[points[:,1]-lo[1],points[:,0]-lo[0]]=1
        corr=cv2.matchTemplate(support,tpl,cv2.TM_CCORR)
        _,value,_,pos=cv2.minMaxLoc(corr)
        value/=tpl.sum()
        if best is None or value>best[0]:
            best=(value,scale,(np.array(pos)-lo)/coarse)
    if best is None:
        raise ValueError("no coarse scale covers sheet")
    center=train.mean(0)
    def transform(points,params):
        return (points-center)*params[:2]+center+params[2:]
    def errors(points,params):
        mapped = transform(points,params)
        return map_coordinates(distance,[mapped[:,1],mapped[:,0]],order=1,mode="constant",cval=50)
    params=np.r_[[best[1]]*2,best[2]+(best[1]-1)*center]
    def loss(p):
        return np.minimum(errors(train,p),12).mean()
    if loss([1,1,0,0])<loss(params):
        params=np.array([1.,1.,0.,0.])
    delta=np.array([.035,.035,12,12])
    res=minimize(loss,params,method="Powell",bounds=list(zip(params-delta,params+delta)))
    if loss(res.x)<loss(params):
        params=res.x
    identity=np.array([1.,1.,0.,0.])
    initial=errors(train,identity)
    if np.mean(initial<=5)>=.75 and np.median(initial)<=2.5:
        params=identity
    mapped=transform(test,params)
    err=errors(test,params)
    support5=float((err<=5).mean())
    supports=[float((errors(test,params+[0,0,dx,dy])<=5).mean()) for dx,dy in [(20,20),(20,-20),(-20,20),(-20,-20)]]
    quality="pass" if len(test)>=80 and support5>=.75 and np.median(err)<=2.5 and support5-max(supports)>=.12 else "review"
    offset=params[2:]+(1-params[:2])*center
    output=dict(matrix=[[params[0],0,offset[0]],[0,params[1],offset[1]]],quality=quality,
                method="official_identity" if np.array_equal(params,identity) else "fitted_wall_edges",
                wall_count=count,test_points=len(test),heldout_wall_support_5px=support5,
                median_error_px=float(np.median(err)),p90_error_px=float(np.percentile(err,90)),
                shifted_control_max=max(supports),identity_support_5px=float((errors(test,[1,1,0,0])<=5).mean()))
    thumb=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    for pts,color in [(transform(train,params),(205,110,0)),(mapped,(0,0,240))]:
        for x,y in np.rint(pts).astype(int):
            cv2.circle(thumb,(x,y),2,color,-1)
    output_dir=ROOT/"registration-overlays"
    output_dir.mkdir(exist_ok=True)
    cv2.imencode(".jpg",cv2.resize(thumb,(800,round(gray.shape[0]*800/gray.shape[1]))))[1].tofile(output_dir/f"{folder.name}.jpg")
    return output


if __name__=="__main__":
    records={}
    for folder in sorted((ROOT/"input").glob("p*")):
        if not (folder/"model.svg").exists():
            continue
        try:
            records[folder.name]=fit(folder)
        except ValueError as exc:
            records[folder.name]=dict(matrix=IDENTITY[:2].tolist(),quality="review",reason=str(exc))
        print(folder.name,records[folder.name],flush=True)
    path=ROOT/"registration.json"
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)
