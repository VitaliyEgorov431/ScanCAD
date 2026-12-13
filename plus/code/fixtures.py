"""Reproducible, artificial wall sheets with known geometry. No imported reference labels."""
import math
from pathlib import Path
import cv2
import numpy as np
from shapely.geometry import Polygon


styles = ("solid", "outline", "hatched", "mixed")
settings = ((1., 0., 0.), (1.45, 0., .6), (1., 1.35, .55), (1.23, 24., .45))


def build(seed, style, settings_index, *, preview=None):
    """Make a grid plan, interrupted walls, furniture, dimension lines, and a title block."""
    rng=np.random.default_rng(seed)
    scale,degrees,blur=settings[settings_index]
    center=np.array([660.,585.])
    m=cv2.getRotationMatrix2D(tuple(center),degrees,scale)
    m[:,2]+=(scale-1)*center
    def transform(points):
        return np.asarray(points)@m[:,:2].T+m[:,2]
    def pixels(points):
        return np.rint(transform(points)).astype(np.int32)
    canvas=np.full((round(1170*scale),round(1320*scale)),255,"uint8")
    def line(points,ink=60,stroke=1,closed=False):
        cv2.polylines(canvas,[pixels(points)],closed,ink,max(1,round(scale*stroke)),cv2.LINE_AA)
    grid_x=np.array([242,515,799,1078])
    grid_y=np.array([240,462,709,918])
    grid_x[1:-1]+=rng.integers(-31,32,size=2)
    grid_y[1:-1]+=rng.integers(-22,23,size=2)
    cases=[]
    voids=[]
    for vertical in [False,True]:
        stations,spans=(grid_x,grid_y) if vertical else (grid_y,grid_x)
        for i,axis in enumerate(stations):
            external=i==0 or i==len(stations)-1
            width=(20 if external else 10)
            boundary=spans[0]-10
            for idx,(left,right) in enumerate(zip(spans,spans[1:])):
                if rng.random() < (.15 if external else .42):continue
                gap=round(rng.uniform(62,107)) if external else 70
                middle=round((left+right)*.5+rng.uniform(-29,29))
                cases.append((vertical,axis,boundary,middle-gap/2,width,external))
                boundary=middle+gap/2
                voids.append((vertical,axis,middle,gap,width,external))
            cases.append((vertical,axis,boundary,spans[-1]+10,width,external))
    for x0,x1 in zip(grid_x,grid_x[1:]):
        for y0,y1 in zip(grid_y,grid_y[1:]):
            x=int((x0+x1)/2);y=int((y0+y1)/2)
            if rng.random()<.78:
                line([(x-40,y-55),(x+40,y-55),(x+40,y-8),(x-40,y-8)],45,closed=True)
                line([(x-35,y-55),(x-35,y-8)],45)
            pos=tuple(pixels([(x-42,y+23)])[0])
            cv2.putText(canvas,f"R{rng.integers(10,99)}  12.5",pos,
                        cv2.FONT_HERSHEY_SIMPLEX,.45*scale,35,1,cv2.LINE_AA)
    for v,axis,mid,gap,w,external in voids:
        def place(pt):
            return (pt[1],pt[0]) if v else pt
        if external:
            for offset in (-3,3):
                line(list(map(place,[(mid-gap/2,axis+offset),(mid+gap/2,axis+offset)])),66)
        else:
            origin=mid-gap/2
            line([place((origin,axis)),place((origin,axis+gap))],32)
            phi=np.linspace(0,np.pi/2,42)
            curve=[place((origin+gap*math.cos(a),axis+gap*math.sin(a))) for a in phi]
            line(curve,107)
    for k in (164,192):
        line([(170,k),(1142,k)],83)
        for t in grid_x:
            line([(t,k-8),(t,k+10)],40)
            line([(t-2,k+2),(t+2,k-2)],40)
    if not degrees or abs(degrees)<3:
        for y in range(976,1089,21):
            line([(822,y),(1101,y)],0)
        for x in (822,959,1101):
            line([(x,976),(x,1081)],0)
        cv2.putText(canvas,"FLOOR PLAN",tuple(pixels([(242,1035)])[0]),
                    cv2.FONT_HERSHEY_SIMPLEX,.86*scale,0,max(2,round(scale*2)),cv2.LINE_AA)
    truth=[];hints=[];kinds=[]
    yy,xx=np.indices(canvas.shape,dtype=np.float32)
    angle=np.deg2rad(40+degrees)
    hatch=np.uint8(np.mod((xx*np.cos(angle)-yy*np.sin(angle))/scale,8.)<1.4)
    for j,(v,axis,a,b,w,ext) in enumerate(cases):
        def points(d,n,l,r):
            pts=np.array([[l,d-n/2],[r,d-n/2],[r,d+n/2],[l,d+n/2]])
            return pts[:,::-1] if v else pts
        shape=points(axis,w,a,b)
        truth.append(Polygon(transform(shape)))
        # Deliberately noisy independent proposals simulate coarse ML hints.
        if rng.random()>.13:
            noisy=points(axis+rng.normal(0,1.9),w*rng.uniform(.78,1.25),a+rng.normal(0,4),b+rng.normal(0,4))
            hints.append(Polygon(transform(noisy)))
        kind=style if style!="mixed" else ("solid" if ext else ("outline" if v else "hatched"))
        kinds.append(kind)
        coords=pixels(shape)
        if kind=="solid":
            cv2.fillPoly(canvas,[coords],0,cv2.LINE_AA)
        elif kind=="hatched":
            mask=np.zeros(canvas.shape,"uint8")
            cv2.fillPoly(mask,[coords],1)
            canvas[(mask&hatch)>0]=0
        line(shape,0,1.45,closed=True)
    # One plausible table and one unsupported hint give a simple false-line control.
    hints.append(Polygon(transform([[822,976],[1101,976],[1101,997],[822,997]])))
    hints.append(Polygon(transform([[387,794],[552,794],[552,806],[387,806]])))
    if blur:
        canvas=cv2.GaussianBlur(canvas,(5,5),blur)
        canvas=np.clip(canvas.astype(float)*.90+17+rng.normal(0,1.7,canvas.shape),0,255).astype("uint8")
    if preview:
        Path(preview).parent.mkdir(exist_ok=True,parents=True)
        cv2.imencode(".png",canvas)[1].tofile(preview)
    return canvas,truth,hints,kinds


def cases():
    for idx in range(len(settings)):
        for style in styles:
            yield (501+idx,style,idx)
