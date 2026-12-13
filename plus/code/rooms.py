"""Reconstruct enclosed room polygons and link material openings to the two sides."""
from dataclasses import dataclass
import cv2
import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon,Point,LineString
from shapely.strtree import STRtree
from geometry import poly_mask,polygons


@dataclass
class Room:
    poly: Polygon
    category: int
    source: str
    fraction: float=0.
    name: str=""


def pieces(binary,min_area,inner=False):
    """Keep connected components, with optional rejection of exterior flood fill."""
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary,connectivity=4)
    H,W=binary.shape
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<min_area or min(w,h)<.4*np.sqrt(min_area):continue
        if inner and (x<=0 or y<=0 or x+w>=W or y+h>=H):continue
        if area<min(w,h)*max(w,h)*.075:continue
        yield labels==i


def outline(piece,scale,tolerance):
    contours,tree=cv2.findContours(piece.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:return []
    result=[]
    for k,c in enumerate(contours):
        if tree[0,k,3]!=-1 or cv2.contourArea(c)<16:continue
        def coords(curve):
            return cv2.approxPolyDP(curve,tolerance,True).reshape(-1,2)/scale
        shell=coords(c)
        if len(shell)<3:continue
        holes=[]
        for j in np.flatnonzero(tree[0,:,3]==k):
            if cv2.contourArea(contours[j])<tolerance**2*4:continue
            ring=coords(contours[j])
            if len(ring)>2:holes.append(ring)
        result.extend(polygons(make_valid(Polygon(shell,holes))))
    return result


def rooms(size,walls,openings,maps=None,mode="hybrid"):
    w,h=size
    f=min(1.,1600/max(size))
    target=(round(w*f),round(h*f))
    scale=np.array(target,dtype=float)/size
    side=max(target)
    minimum=.00052*side**2
    if maps is None and mode=="maps":raise ValueError("Provide CubiCasa --maps with room_ids")
    classes=None
    if maps is not None and mode!="geometry":
        with np.load(maps,allow_pickle=False) as data:
            classes=cv2.resize(data["room_ids"],target,interpolation=cv2.INTER_NEAREST)
    def kernel(radius):
        r=max(1,round(radius*side))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    def grid_shape(p):
        return Polygon(np.asarray(p.exterior.coords)*scale,[np.asarray(r.coords)*scale for r in p.interiors])
    masks=[grid_shape(p) for wall in walls for p in polygons(wall)]
    solid=poly_mask(masks,target)
    bridges=[]
    for item in openings:
        # A geometric discontinuity can close a room for occupancy purposes
        # without being promoted to a door or window symbol.
        if item.kind=="OPENING" and item.length>.085*max(size):continue
        pad=max(3/f,item.depth*.4)
        bridges.append(grid_shape(item.poly(pad,max(1/f,item.depth*.10))))
    barrier=solid | poly_mask(bridges,target)
    barrier=cv2.morphologyEx(barrier,cv2.MORPH_CLOSE,kernel(.0044))
    occupied=np.zeros_like(barrier)
    found=[]
    def put(piece,source,category,fraction):
        shapes=outline(piece,scale,max(1.,side*.00135))
        accepted=[p for p in shapes if p.area*f*f>=.70*minimum]
        if accepted:
            occupied[piece]=1
            found.extend(Room(p,int(category),source,float(fraction)) for p in accepted)
    if mode!="maps":
        for region in pieces(1-barrier,minimum,inner=True):
            category=0;support=0.
            if classes is not None:
                hist=np.bincount(classes[region],minlength=12)
                total=hist.sum()
                hist[[0,1,2,8]]=0
                category=int(hist.argmax())
                support=hist.sum()/max(1,total)
                if support<.35:continue
            put(region,"Enclosed",category,support)
    if classes is not None:
        regions=[]
        for value in np.unique(classes):
            if value<3 or value==8:continue
            region=cv2.morphologyEx(np.uint8(classes==value),cv2.MORPH_OPEN,kernel(.0030))
            region=cv2.morphologyEx(region,cv2.MORPH_CLOSE,kernel(.0027))
            for block in pieces(region,minimum):
                compact=block & (occupied==0)
                if compact.sum()<.46*block.sum():continue
                if mode!="maps":
                    compact&=barrier==0
                for piece in pieces(np.uint8(compact),minimum):
                    put(piece,"Semantic",value,(classes[piece]==value).mean())
    return sorted(found,key=lambda r:(round(r.poly.centroid.y/30),r.poly.centroid.x))


def assign_names(items,doc):
    text=[]
    for entity in doc.modelspace().query('TEXT[layer=="OCR_TEXT"]'):
        word=entity.dxf.text.strip()
        if sum(ch.isalpha() for ch in word)<3 or any(ch.isdigit() for ch in word):continue
        if len(word)>34:continue
        x,y,_=entity.dxf.insert
        text.append((Point(x,-y),word))
    for room in items:
        choices=[(p.distance(room.poly.centroid),word) for p,word in text if room.poly.contains(p)]
        if choices:
            room.name=min(choices)[1]


def side_rooms(item,items,tree,side):
    if tree is None:return []
    neighbors=[]
    # Read each side independently. An exterior wall can have only one room.
    for sign in (-1,1):
        candidates=[]
        for offset in (-.20,0.,.20):
            start=item.center+item.axis*offset*item.length
            reach=max(.015*side,1.35*item.depth)
            ray=LineString([start,start+item.normal*reach*sign])
            for k in tree.query(ray,predicate="intersects"):
                candidates.append((items[k].poly.intersection(ray).distance(Point(start)),int(k)))
        if candidates:neighbors.append(min(candidates)[1])
    return list(dict.fromkeys(neighbors))
