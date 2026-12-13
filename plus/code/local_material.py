"""Use scan-local solid and contour evidence independently; optional noisy ML priors."""
from dataclasses import dataclass
import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from geometry import poly_mask, rotations, generate
from ribbons import axes, box, outline_candidates, raster_cut


def orientations(ink):
    """Estimate slight deskew from the weighted median of long structural line angles."""
    side=max(ink.shape)
    lines=cv2.HoughLinesP(ink,1,np.pi/720,threshold=max(20,round(.033*side)),
                          minLineLength=.060*side,maxLineGap=3)
    if lines is None:
        yield 0.
        return
    vec=lines.reshape(-1,4)[:,2:]-lines.reshape(-1,4)[:,:2]
    theta=(np.degrees(np.arctan2(vec[:,1],vec[:,0]))+45)%90-45
    lengths=np.linalg.norm(vec,axis=1)
    levels=np.rint(theta).astype(int)%90
    histogram=np.bincount(levels,weights=lengths,minlength=90)
    selected=[]
    for angle in np.argsort(-histogram):
        if histogram[angle]<max(side*.2,histogram.max()*.09):break
        if any(abs((angle-deg+45)%90-45)<3.5 for deg in selected):continue
        close=(theta-angle+45)%90-45
        idx=np.flatnonzero(abs(close)<=1.05)
        order=idx[np.argsort(close[idx])]
        center=angle+close[order[np.searchsorted(np.cumsum(lengths[order]),.5*lengths[order].sum())]]
        center=(center+45)%90-45
        if abs(center)<.17:center=0.
        else:
            # Maximize the sharpness of the two projections to remove the
            # remaining sub-degree tilt on long single-pixel strokes.
            yy,xx=np.nonzero(ink)
            step=max(1,len(xx)//62000)
            x=xx[::step];y=yy[::step]
            def sharpness(deg):
                c=np.cos(np.deg2rad(deg));s=np.sin(np.deg2rad(deg))
                score=0.
                for values in (c*x+s*y,c*y-s*x):
                    coord=values+side*2
                    low=coord.astype(int);weight=coord-low
                    hist=np.bincount(low,weights=1-weight,minlength=side*4)+np.bincount(low+1,weights=weight,minlength=side*4)
                    score+=np.sqrt((hist*hist).sum())
                return score
            center=max(np.linspace(center-.36,center+.36,25),key=sharpness)
        selected.append(center)
        yield float(center)
        if len(selected)>=4:break
    if not any(abs(deg)<=2.9 for deg in selected):yield 0.


@dataclass
class Pair:
    poly: Polygon
    center: np.ndarray
    u: np.ndarray
    n: np.ndarray
    length: float
    width: float
    cap: float
    stroke: float
    interior: float
    faces: float
    grid: bool=False
    joined: bool=False


def pair_evidence(poly,gray,*,joined=False):
    """Recover the external edges of each band and the extent of the wall along both faces."""
    coords=axes(poly)
    if coords is None:return
    c,u,n,l,w=coords
    side=max(gray.shape)
    if l<max(2.15*w,.013*side) or w<2:return
    # Measure ink along a wall strip in the candidate coordinate frame.
    padding=max(5,round(w*.8))
    margin=max(4,round(w*.36))
    hh=round(w)+2*margin+1
    ww=round(l)+2*padding+1
    matrix=np.column_stack((u,n,c-u*(ww-1)/2-n*(hh-1)/2))
    strip=cv2.warpAffine(gray,matrix,(ww,hh),
                         flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=255)
    ink=strip<178
    trim=round(.085*l)+padding
    run=ink[:,trim:ww-trim].mean(axis=1)
    sides=[]
    for expected in [margin,hh-1-margin]:
        central=np.arange(max(0,expected-2),min(hh,expected+3))
        idx=central[np.argmax(run[central]-.09*abs(central-expected))]
        if run[idx]<.66:return
        start=stop=idx
        while start>0 and run[start-1]>.62:start-=1
        while stop+1<hh and run[stop+1]>.62:stop+=1
        sides.append((start,stop,idx))
    (a,b,y1),(d,e,y2)=sides
    if d-b<=1:return
    band=min(b-a+1,e-d+1)
    # Repeated wide lines often describe the material itself. Very fine lines
    # tend to represent its mathematical boundary.
    top=a+min(.5,(b-a)*.16)
    bottom=e-min(.5,(e-d)*.16)
    if top<=.5 or bottom>hh-1.5:return
    pa=ink[max(0,y1-1):y1+2].any(0)
    pb=ink[max(0,y2-1):y2+2].any(0)
    supported=(pa & pb).astype(np.uint8)
    structural=cv2.morphologyEx(supported[None],cv2.MORPH_CLOSE,np.ones((1,3),np.uint8))[0]
    x0=padding;x1=ww-1-padding
    while x0>0 and structural[x0-1]:x0-=1
    while x1<ww-1 and structural[x1+1]:x1+=1
    while x0<x1 and not structural[x0]:x0+=1
    while x1>x0 and not structural[x1]:x1-=1
    if x1-x0<.8*l or x1-x0<2.1*(bottom-top):return
    evidence=supported[x0:x1+1].mean()
    if evidence<.72:return
    cap_radius=max(3,round(w*.42))
    cover=ink[y1:y2+1].mean(axis=0)
    cap=min(np.max(cover[max(0,x-cap_radius):x+cap_radius+1]) for x in (x0,x1))
    interior=float(ink[b+1:d,trim:ww-trim].mean())
    center=c+u*((x1+x0+1-ww)/2)+n*((bottom+top+1-hh)/2)
    shape=box(center,u,n,x1-x0,bottom-top)
    return Pair(shape,center,u,n,x1-x0,bottom-top,float(cap),band,interior,float(evidence),joined=joined)


def augment(pairs,gray):
    """Combine two adjoining material bands and exclude repeating cells of title blocks."""
    out=[]
    if not pairs:return out
    centers=np.array([p.center for p in pairs])
    tangents=np.array([p.u for p in pairs])
    lengths=np.array([p.length for p in pairs])
    widths=np.array([p.width for p in pairs])
    side=max(gray.shape)
    for k,item in enumerate(pairs):
        x=(centers-item.center)@item.u
        y=(centers-item.center)@item.n
        ends=np.column_stack((x-lengths/2,x+lengths/2))
        overlap=np.minimum(ends[:,1],item.length/2)-np.maximum(ends[:,0],-item.length/2)
        close=(abs(tangents@item.u)>.999)&(overlap>.82*np.minimum(lengths,item.length))
        same=close & (abs(widths-item.width)<max(item.width*.12,1.)) & (abs(lengths-item.length)<item.length*.1)
        near=same & (abs(y)<=4.5*item.width) & (abs(y)>=.60*item.width)
        if near.sum()>=2 and len(np.unique(np.rint(y[near]/item.width)))>=2:
            item.grid=True
        linked=close & (abs(y)<=.55*(widths+item.width)) & (abs(y)>=.24*(widths+item.width))
        for j in np.flatnonzero(linked):
            if j<=k:continue
            neighbor=pairs[j]
            widest=max(neighbor.width,item.width)
            if widest>3*min(neighbor.width,item.width):continue
            if max(neighbor.interior,item.interior)<.075:continue
            if min(neighbor.stroke,item.stroke)<1.5:continue
            top=min(-item.width/2,y[j]-neighbor.width/2)
            bottom=max(item.width/2,y[j]+neighbor.width/2)
            if bottom-top>.033*side:continue
            left=max(-item.length/2,ends[j,0]);right=min(item.length/2,ends[j,1])
            center=item.center+item.u*(left+right)*.5+item.n*(top+bottom)*.5
            joined=pair_evidence(box(center,item.u,item.n,right-left,bottom-top),gray,joined=True)
            if joined and joined.cap>.64 and joined.faces>.82:
                out.append(joined)
    return out


def collect(gray):
    sharpened=cv2.addWeighted(gray,1.63,cv2.GaussianBlur(gray,(5,5),.85),-.63,0.)
    props=outline_candidates(sharpened,orientations)
    side=max(gray.shape)
    pairs=[]
    for entry in props:
        if entry["contrast"]<.63 or entry["length"]<max(2*entry["width"],.013*side):continue
        valid=pair_evidence(entry["poly"],sharpened)
        if valid:pairs.append(valid)
    merged=augment(pairs,sharpened)
    items=[p for p in pairs+merged if not p.grid]
    score=lambda p:p.length*np.sqrt(p.width)*(.5+p.cap)*p.faces*(1.9 if p.joined else 1)
    return sorted(items,key=score,reverse=True)


def best_overlap(poly,items,tree):
    if tree is None:return 0,0,None
    best_cover=best_iou=0.
    best=None
    for index in tree.query(poly,predicate="intersects"):
        other=items[index]
        inter=poly.intersection(other).area
        best_cover=max(best_cover,inter/max(1e-8,poly.area))
        iou=inter/max(1e-8,poly.area+other.area-inter)
        if iou>best_iou:
            best_iou=iou;best=int(index)
    return best_cover,best_iou,best


def is_infill(pair,bodies,index,params):
    """A narrow frame between two wider, collinear wall ends is usually a window."""
    for sign in (-1,1):
        terminal=pair.center+pair.u*(pair.length*sign/2)
        area=box(terminal,pair.u,pair.n,3.8*pair.width,1.3*pair.width)
        supported=False
        for j in index.query(area,predicate="intersects"):
            if params[j] is None:continue
            c,u,n,l,w=params[j]
            if w<=1.55*pair.width or l<.92*w or abs(pair.u@u)<.993:continue
            if abs((c-pair.center)@pair.n)>.37*w:continue
            if (c-terminal)@pair.u*sign<-.35*pair.width:continue
            supported=True;break
        if not supported:return False
    return True


def local_result(gray,mask,cubi):
    """Treat trustworthy filled and outlined local material separately, retaining the original trace."""
    shapes,refs,diag=generate(gray,mask,cubi,"cut")
    global_fill=diag["filled"] and diag["fit_ink_iou"]>diag["base_ink_iou"]+.01
    # On a sheet that appears predominantly solid the additional outlines
    # still have to exhibit two supported faces on the source scan.
    pairs=collect(gray)
    side=max(gray.shape)
    primary=list(mask or cubi)
    model_tree=STRtree(primary) if primary else None
    pair_tree=STRtree([p.poly for p in pairs]) if pairs else None
    if global_fill:
        # Additional very thin contours of a wall or a grid can survive a
        # morphological filter. Exclude them from the solid selection.
        keep=[]
        for i,p in enumerate(shapes):
            ax=axes(p)
            if ax is not None and ax[-1]<max(3.,.0016*side) and ax[-2]>6*ax[-1]:
                continue
            keep.append(i)
        shapes=[shapes[i] for i in keep];refs=[refs[i] for i in keep]
    elif primary:
        # Retain model-supplied geometry unless an independently reconstructed
        # geometric pair gives close alignment with both sides and both ends.
        for i,p in enumerate(shapes):
            _,agreement,idx=best_overlap(p,[v.poly for v in pairs],pair_tree)
            if idx is not None and agreement>.66:
                best=pairs[idx]
                if best.cap>.78 and best.faces>.9 and best.length>3.2*best.width:
                    shapes[i]=best.poly
    nsolid=len(shapes) if global_fill else 0
    occupied=poly_mask(shapes,(gray.shape[1],gray.shape[0]))
    bodies=[*shapes,*(p.poly for p in pairs)]
    index=STRtree(bodies)
    params=[axes(p) for p in bodies]
    new_count=0
    for j,item in enumerate(pairs):
        p=item.poly
        model_cover,agreement,_=best_overlap(p,primary,model_tree)
        supported=model_cover>.50
        if item.faces<.80:continue
        if not supported:
            if item.cap<.68 or item.length<max(.022*side,2.7*item.width):continue
            if item.stroke<.00070*side and item.cap<.94:continue
            if item.stroke<.00115*side and item.width<.0053*side and item.length<.095*side:continue
            if global_fill and item.length<.062*side:continue
            if is_infill(item,bodies,index,params):continue
        if global_fill and not supported and item.stroke<.00070*side:continue
        if item.cap<.40:continue
        x,y,X,Y=p.bounds
        left=max(0,int(x));top=max(0,int(y))
        right=min(gray.shape[1],int(X)+2);bottom=min(gray.shape[0],int(Y)+2)
        if right<=left or bottom<=top:continue
        candidate=poly_mask([p],(right-left,bottom-top),(left,top))
        sub=occupied[top:bottom,left:right]
        if (candidate&sub).sum()>.22*candidate.sum():continue
        sub|=candidate
        shapes.append(p);refs.append(f"P{j+1}");new_count+=1
    diag.update(local_solid=nsolid,local_pairs=len(pairs),local_added=new_count,
                render_fill=[i<nsolid for i in range(len(shapes))])
    return shapes,refs,diag
