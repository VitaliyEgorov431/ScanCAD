"""Opening candidates from collinear wall gaps, source ink and optional CubiCasa symbols."""
from dataclasses import dataclass
import json
import math
import cv2
import numpy as np
from shapely.geometry import LineString,Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from geometry import clean,polygons
from ribbons import axes,box


@dataclass
class Opening:
    center: np.ndarray
    axis: np.ndarray
    normal: np.ndarray
    length: float
    depth: float
    kind: str
    origin: str
    confidence: float=0.
    arc: object=None
    frame: object=None
    contact: tuple=()
    bridge: bool=False
    door_score: float=0.
    window_score: float=0.

    def poly(self,extra=0.,thicker=0.):
        return box(self.center,self.axis,self.normal,self.length+2*extra,self.depth+2*thicker)

    def trace_zone(self):
        rect=self.poly(extra=min(self.depth*.22,self.length*.06),thicker=self.depth*.25)
        if self.arc is not None:
            pts=np.array(self.arc["points"])
            return unary_union([rect,Polygon([self.arc["hinge"],*pts]).buffer(2.)])
        return rect


def from_pred(path,size):
    if not path:return []
    row=json.loads(path.read_text(encoding="utf-8-sig"))
    scale=np.array(size,dtype=float)/[row["width"],row["height"]]
    typed=row.get("typed") or list(zip(row.get("types",[]),row.get("openings",[])))
    result=[]
    for k,raw in typed:
        if int(k) not in (1,2):continue
        shape=clean(np.array(raw,dtype=float)*scale)
        if shape.area<=2:continue
        params=axes(shape)
        if not params:continue
        c,u,n,l,w=params
        if l<5 or w<1:continue
        result.append(Opening(c,u,n,l,w,"WINDOW" if int(k)==1 else "DOOR","CubiCasa",.65))
    return result


def gaps(walls,side):
    """Trace a ray from each straight wall end to the first aligned wall face."""
    index=STRtree(walls)
    for i,wall in enumerate(walls):
        if wall.area<side*side*.000012:continue
        params=axes(wall)
        if not params:continue
        c,u,n,length,width=params
        if width<side*.0013 or width>side*.033 or wall.area<.63*width*length:continue
        if length<.8*width:continue
        for sign in (-1,1):
            start=c+u*length*.5*sign
            d=sign*u
            normal=sign*n
            distances=[]
            neighbors=[]
            for offset in (-.24,0,.24):
                p=start+normal*width*offset
                ray=LineString([p,p+d*side*.139])
                nearest=(float("inf"),None)
                for j in index.query(ray,predicate="intersects"):
                    if j==i:continue
                    along=ray.project(walls[j].intersection(ray).centroid)
                    if along<0:continue
                    anchor=LineString([p,p+d*.001])
                    dist=walls[j].intersection(ray).distance(anchor)
                    if dist<nearest[0]:nearest=(dist,int(j))
                if nearest[1] is not None:
                    distances.append(nearest[0]);neighbors.append(nearest[1])
            if len(distances)<2:continue
            span=float(np.median(distances))
            if span<max(.012*side,.87*width) or span>.137*side:continue
            if sum(abs(v-span)<max(3.,width*.39) for v in distances)<2:continue
            j=neighbors[int(np.argmin(abs(np.array(distances)-span)))]
            center=start+d*span*.5
            item=Opening(center,d,normal,span,width,"OPENING","Gap",contact=(i,j),bridge=True)
            footprint=item.poly(0,-width*.20)
            occupied=sum(footprint.intersection(walls[j]).area for j in index.query(footprint,predicate="intersects"))
            if occupied<.15*footprint.area:yield item


def equivalent(a,b):
    if abs(a.axis@b.axis)<.80:return False
    cross=abs((a.center-b.center)@a.normal)
    along=abs((a.center-b.center)@a.axis)
    if cross>max(a.depth,b.depth)*.8+1.5:return False
    extent=min(a.length/2,along+b.length/2)-max(-a.length/2,along-b.length/2)
    return extent>=.50*min(a.length,b.length)


def inside_quadrant(centers,ax,ny,radii,frame):
    """Analytic bounds of a 90 degree arc, its hinge and straight leaf.

    The extrema of a*cos(t)+b*sin(t) on [0,pi/2] are at the endpoints
    or, when a and b have the same sign, at the signed vector norm.
    """
    norm=np.hypot(ax,ny)
    low=np.where((ax<=0)&(ny<=0),-norm,np.minimum(ax,ny))
    high=np.where((ax>=0)&(ny>=0),norm,np.maximum(ax,ny))
    minimum=centers+radii[:,None]*np.minimum(0.,low)
    maximum=centers+radii[:,None]*np.maximum(0.,high)
    limit=np.array([frame[1]-1,frame[0]-1],dtype=float)
    return np.all((minimum>=-1.e-6)&(maximum<=limit+1.e-6),axis=1)


def inspect(item,dark):
    """Verify a quarter-circle leaf and longitudinal frame strokes against the raw scan."""
    c,u,n,l,h=item.center,item.axis,item.normal,item.length,item.depth
    # Keep a copy of the points for the native CAD representation.
    def evidence(xy):
        x,y=np.rint(xy).astype(int).reshape(-1,2).T
        # Outside the source image there is no evidence for a drawn stroke.
        valid=(x>=0)&(x<dark.shape[1])&(y>=0)&(y<dark.shape[0])
        values=np.zeros(len(x),dtype=dark.dtype)
        values[valid]=dark[y[valid],x[valid]]
        return values.reshape(xy.shape[:-1])
    samples=max(30,min(round(l),192))
    q=np.linspace(-.405,.405,samples)
    offsets=np.linspace(-.59*h,.59*h,max(7,round(h*1.18)+1))
    pos=c+q[None,:,None]*l*u+offsets[:,None,None]*n
    profile=evidence(pos).mean(1)
    maxima=[]
    for i in np.argsort(-profile):
        if profile[i]<.42:break
        if any(abs(offsets[i]-offsets[j])<max(2.5,h*.14) for j in maxima):continue
        if maxima:
            if max(np.min(profile[min(i,j):max(i,j)+1]) for j in maxima)>.45:continue
        maxima.append(int(i))
        if len(maxima)>=3:break
    window=0.
    if maxima:
        strength=profile[maxima]
        window=.66*strength[0]+.20*(strength[1] if len(maxima)>1 else 0)+.14*(profile<.34).mean()
        if (profile>.65).mean()>.75:window*=.65
        item.frame=[float(offsets[i]) for i in maxima]
    angles=np.linspace(.09,math.pi/2-.09,52)
    charts=[]
    for end in (-1,1):
        for face in (-1,1):
            for shift in (-.40,0.,.40):
                hinge=c+u*l*.5*end+n*h*shift
                for scale in (.94,1.,1.045):
                    charts.append((hinge,-end*u,face*n,l*scale))
    centers=np.array([v[0] for v in charts])
    ax=np.array([v[1] for v in charts])
    ny=np.array([v[2] for v in charts])
    radii=np.array([v[3] for v in charts])
    direction=ax[:,None,:]*np.cos(angles)[None,:,None]+ny[:,None,:]*np.sin(angles)[None,:,None]
    circle=centers[:,None,:]+direction*radii[:,None,None]
    arc=evidence(circle).mean(1)
    leaf=centers[:,None,:]+ny[:,None,:]*radii[:,None,None]*np.linspace(.1,.94,48)[None,:,None]
    door=evidence(leaf).mean(1)
    delta=np.clip(l*.057,3.8,9)
    side=(evidence(circle+delta*direction).mean(1)+evidence(circle-delta*direction).mean(1))*.5
    score=.68*arc+.32*door-.13*side
    valid_pose=inside_quadrant(centers,ax,ny,radii,dark.shape)
    item.arc=None
    item.door_score=0.
    item.window_score=float(window)
    if not valid_pose.any():
        return
    i=int(np.where(valid_pose,score,-np.inf).argmax())
    item.door_score=float(score[i])
    if arc[i]>.47 and door[i]>.38 and score[i]>.50:
        a,b,d,r=charts[i]
        phi=np.linspace(0,math.pi/2,44)
        pts=a+r*(np.cos(phi)[:,None]*b+np.sin(phi)[:,None]*d)
        item.arc=dict(hinge=list(a),points=pts.tolist(),radius=float(r))


def find_openings(gray,walls,predictions=None,mode="hybrid"):
    size=(gray.shape[1],gray.shape[0])
    side=max(size)
    # Use a small tolerance for rasterization and scan blur.
    contrast=(255-gray).astype(np.float32)/255
    radius=max(1,round(.00075*side))
    dark=cv2.dilate(contrast,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
    supplied=from_pred(predictions,size) if mode!="geometry" else []
    candidates=[] if mode=="predictions" else list(gaps(walls,side))
    result=[]
    for initial in supplied:
        matches=[opening for opening in candidates if equivalent(opening,initial)
              and .56<=opening.length/initial.length<=1.65]
        if matches:
            opening=min(matches,key=lambda p:np.linalg.norm(p.center-initial.center)+.5*abs(p.length-initial.length))
            item=Opening(opening.center,opening.axis,opening.normal,opening.length,opening.depth,initial.kind,
                         "CubiCasa+Gap",.80,contact=opening.contact,bridge=True)
        else:item=initial
        inspect(item,dark)
        if mode=="hybrid" and item.arc is not None and item.door_score>.61:item.kind="DOOR"
        elif mode=="hybrid" and item.kind=="DOOR" and item.arc is None and item.window_score>.79:item.kind="WINDOW"
        if item.kind=="DOOR" and item.arc or item.kind=="WINDOW" and item.window_score>.64:
            item.confidence+=.15
        if not any(equivalent(item,kept) for kept in result):result.append(item)
    additional=[]
    for item in candidates:
        if any(equivalent(item,kept) for kept in result):continue
        inspect(item,dark)
        if item.arc is not None and item.door_score>.53:
            item.kind="DOOR";item.confidence=item.door_score
        elif item.window_score>.66:
            item.kind="WINDOW";item.confidence=item.window_score
        else:
            item.confidence=.25
        additional.append(item)
    for item in sorted(additional,key=lambda x:-x.confidence):
        if not any(equivalent(item,kept) for kept in result):result.append(item)
    tree=STRtree(walls)
    for item in result:
        if item.contact:continue
        adjacent=[]
        for sign in (-1,1):
            point=item.center+sign*item.length*.5*item.axis
            rect=box(point,item.axis,item.normal,item.depth*1.3+4,item.depth*1.8+4)
            hits=tree.query(rect,predicate="intersects")
            if len(hits):
                adjacent.append(int(max(hits,key=lambda j:rect.intersection(walls[j]).area)))
        item.contact=tuple(dict.fromkeys(adjacent))
    return result
