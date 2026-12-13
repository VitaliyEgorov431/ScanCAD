"""Find face pairs on contour drawings and refine straight, mask-supported members."""
import math
import cv2
import numpy as np
from shapely.geometry import Polygon


def axes(poly):
    p=np.asarray(poly.minimum_rotated_rectangle.exterior.coords[:4])
    v=np.roll(p,-1,axis=0)-p
    sizes=np.linalg.norm(v,axis=1)
    if sizes.min()<.25:return None
    u=v[sizes.argmax()]/sizes.max()
    return p.mean(0),u,np.array([-u[1],u[0]]),sizes.max(),sizes.min()


def box(center,u,n,length,width):
    a=center-u*(length*.5)
    b=center+u*(length*.5)
    return Polygon([a-n*width*.5,b-n*width*.5,b+n*width*.5,a+n*width*.5])


def strips(image, gray, kernel, min_gap, max_gap, offset, inverse, swap):
    """Track pairs of adjacent ink strokes in a nearly upright frame."""
    closed=cv2.morphologyEx(image,cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))
    ruled=cv2.morphologyEx(closed,cv2.MORPH_OPEN,np.ones((1,kernel),np.uint8))
    d=np.diff(np.pad(ruled.astype(np.int8),((1,1),(0,0))),axis=0)
    x,t=np.nonzero((d==1).T)
    xx,b=np.nonzero((d==-1).T)
    assert np.array_equal(x,xx)
    # Keep one run per near-vertical coordinate, paired with the next parallel ink band.
    mid=(t+b-1)*.5
    gap=np.diff(mid)
    ok=(np.diff(x)==0)&(gap>=min_gap)&(gap<=max_gap)&(t[1:]>b[:-1])
    events=zip(x[:-1][ok].tolist(),mid[:-1][ok].tolist(),mid[1:][ok].tolist())
    active=[];finished=[];prev=-2
    for pos,a,bottom in events:
        if pos!=prev:
            finished.extend(r for r in active if r[1]<pos-3)
            active=[r for r in active if r[1]>=pos-3]
            prev=pos
        for r in active:
            tolerance=min(2.5,.20*(r[3]-r[2])+.5)
            if r[1]!=pos and abs(a-r[2])<=tolerance and abs(bottom-r[3])<=tolerance:
                r[1]=pos;r[4].append(a);r[5].append(bottom)
                break
        else:
            active.append([pos,pos,a,bottom,[a],[bottom]])
    finished.extend(active)
    for x0,x1,_,_,top,down in finished:
        length=x1-x0
        if length<kernel*.85 or len(top)<.65*length:continue
        y0,y1=np.median(top),np.median(down)
        t=y1-y0
        if length<max(.9*kernel,1.35*t):continue
        face_a,face_b=round(y0),round(y1)
        strip=gray[face_a:face_b+1,x0:x1+1]
        if strip.size==0:continue
        # A pair of very faint lines is often dimensioning. Strong, continuous
        # strokes and perpendicular junction evidence are scored independently.
        contrast=min(1-np.min(gray[max(0,y-1):y+2,x0:x1+1],axis=0).mean()/255 for y in (face_a,face_b))
        ends=[]
        for x in (x0,x1):
            reach=max(4,round(t*.35))
            samples=gray[face_a:face_b+1,max(0,x-reach):x+reach+1]
            ends.append(float(np.max((samples<170).mean(axis=0))))
        xy=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
        if swap:xy=xy[:,::-1]
        shape=Polygon(xy@inverse[:,:2].T+inverse[:,2]+offset)
        if not shape.is_valid or shape.area<1.:continue
        yield dict(poly=shape,length=length,width=t,contrast=float(contrast),
                   ends=min(ends),endmean=np.mean(ends),dark=float((strip<170).mean()))


def outline_candidates(gray, rotations):
    h,w=gray.shape
    kernel=max(12,round(max(h,w)*.010))
    ink=np.uint8(gray<177)
    min_gap=max(3.,.00155*max(h,w))
    max_gap=max(h,w)*.026
    proposals=[]
    for deg in rotations(ink):
        size=np.array([w,h])
        mat=cv2.getRotationMatrix2D(tuple(size/2),deg,1.)
        dim=np.ceil(abs(mat[:,:2])@size).astype(int)
        mat[:,2]+=(dim-size)/2
        inverse=cv2.invertAffineTransform(mat)
        rotated=cv2.warpAffine(gray,mat,tuple(dim),borderValue=255) if deg else gray
        dark=np.uint8(rotated<177)
        for swap in (False,True):
            a=np.ascontiguousarray(dark.T if swap else dark)
            levels=np.ascontiguousarray(rotated.T if swap else rotated)
            proposals.extend(strips(a,levels,kernel,min_gap,max_gap,0,inverse,swap))
    if not proposals:return []
    hist=np.zeros(int(max_gap)+4,float)
    for item in proposals:
        if item["contrast"]>.68 and item["length"]>2.8*item["width"]:
            hist[int(round(item["width"]))]+=item["length"]
    smooth=np.convolve(hist,np.array([.25,.67,1.,.67,.25]),mode="same")
    threshold=max(max(h,w)*.07,smooth.max()*.08)
    for item in proposals:
        item["common"]=smooth[int(round(item["width"]))]>=threshold
    return sorted(proposals,key=lambda x:-x["length"]*np.sqrt(x["width"])*x["contrast"]*(.3+x["endmean"]))


def raster_cut(shape,gray):
    """Cut through conspicuously narrow bridges in a mask, using a long strip profile."""
    params=axes(shape)
    if params is None:return [shape]
    center,u,n,length,width=params
    if length<3.6*width or length<24 or width<4:return [shape]
    xy = np.asarray(shape.exterior.coords)
    pts=np.column_stack(((xy-center)@u+length/2,(xy-center)@n+width/2))
    rows,cols=max(2,round(width)+1),max(2,round(length)+1)
    local=np.zeros((rows,cols),np.uint8)
    cv2.fillPoly(local,[np.rint(pts).astype("int32")],1)
    for interior in shape.interiors:
        z=np.asarray(interior.coords)
        v=np.column_stack(((z-center)@u+length/2,(z-center)@n+width/2))
        cv2.fillPoly(local,[np.rint(v).astype("int32")],0)
    xy=center-u*length*.5-n*width*.5
    mapping=np.column_stack((u,n,xy))
    patch=cv2.warpAffine(gray,mapping,(cols,rows),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=255)
    coverage=local.sum(0)
    unit=np.percentile(coverage,70)
    if unit<4:return [shape]
    # Real narrow continuous ink retains its original extent even where the
    # model has produced a thin connecting neck.
    dark=(patch<145).mean(axis=0)
    gap=(coverage<unit*.43)&(dark<.33)
    size=max(3,round(unit*.22))
    gap=cv2.morphologyEx(np.uint8(gap)[None],cv2.MORPH_CLOSE,np.ones((1,size),np.uint8))[0]
    bounds=np.diff(np.pad(gap.astype(np.int8),1))
    left=np.flatnonzero(bounds==1);right=np.flatnonzero(bounds==-1)
    remaining=shape
    for a,b in zip(left,right):
        if b-a<max(4,unit*.4) or a<unit*.35 or cols-b<unit*.35:continue
        void=box(center+u*((a+b-1)/2-length/2),u,n,b-a,width+4)
        remaining=remaining.difference(void)
    from geometry import polygons
    pieces=[p for p in polygons(remaining) if p.area>max(3,unit**2*.10)]
    if len(pieces)>1 and sum(p.area for p in pieces)>=.75*shape.area:
        return pieces
    return [shape]


def supported_sides(poly,image):
    params=axes(poly)
    if params is None:return 0.
    c,u,n,l,w=params
    offsets=np.linspace(-l*.46,l*.46,max(9,int(l*.75)))
    scores=[]
    for s in (-.5,.5):
        xy=c+n*w*s+offsets[:,None]*u
        x,y=np.rint(xy).astype(int).T
        scores.append((1-image[y.clip(0,image.shape[0]-1),x.clip(0,image.shape[1]-1)]/255).mean())
    return float(min(scores))


def fit_to_scan(shape,gray,proposals):
    params=axes(shape)
    if params is None:return shape
    c,u,n,l,w=params
    if l<2*w or l<18 or w<2 or shape.interiors:return shape
    # Constrain the candidate by the approximate mask and require real evidence
    # on both faces every time we simplify a noisy shape to a straight strip.
    options=[]
    for item in proposals:
        p=item["poly"]
        if not p.intersects(shape):continue
        inter=p.intersection(shape).area
        iou=inter/max(1e-8,shape.area+p.area-inter)
        if iou>=.65 and item["contrast"]>.83:
            options.append((iou+.18*item["contrast"],p))
    if options:
        return max(options,key=lambda e:e[0])[1]
    xy=np.asarray(shape.exterior.coords)
    optimal=shape
    best=-1
    angle=np.arctan2(u[1],u[0])
    snap=round(angle/(np.pi/4))*(np.pi/4)
    choices=[angle]
    if abs(snap-angle)<=np.deg2rad(3):choices.append(snap)
    for phi in choices:
        d=np.array([math.cos(phi),math.sin(phi)])
        normal=np.array([-d[1],d[0]])
        low,high=np.min(xy@d),np.max(xy@d)
        center=(low+high)*.5
        t=shape.area/(high-low)
        mid=np.asarray(shape.centroid.coords[0])@normal
        offsets=np.arange(-min(5.,t*.38),min(5.,t*.38)+.31,.5)
        coords=np.linspace(low+.09*(high-low),high-.09*(high-low),max(9,int(.6*l)))
        starts=[]
        for sign in (-1,1):
            expected=mid+sign*t/2
            levels=expected+offsets
            pts=coords[:,None,None]*d+levels[None,:,None]*normal
            v=cv2.remap(gray,np.float32(pts[:,:,0]),np.float32(pts[:,:,1]),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
            contrast=(1.-v/255).mean(0)
            weighted=contrast-.055*abs(offsets)
            i=int(weighted.argmax())
            starts.append((levels[i],contrast[i]))
        thickness=starts[1][0]-starts[0][0]
        support=min(e[1] for e in starts)
        if support<.73 or not .72*t<=thickness<=1.32*t:continue
        proposal=box(d*center+normal*((starts[0][0]+starts[1][0])*.5),d,normal,high-low,thickness)
        iou=shape.intersection(proposal).area/shape.union(proposal).area
        score=support+.4*iou
        if iou>=.72 and score>best:
            best=score;optimal=proposal
    return optimal


def recover_pairs(proposals,bases,gray,spatial_hints=True):
    from geometry import poly_mask
    h,w=gray.shape
    occupied=poly_mask(bases,(w,h))
    near=cv2.dilate(occupied,np.ones((15,15),np.uint8))
    kept=[]
    for item in proposals:
        p=item["poly"];l=item["length"];t=item["width"]
        if not item["common"] or item["contrast"]<.84:continue
        if min(item["dark"],1-item["dark"])<.04:continue
        x,y,X,Y=p.bounds
        left,top=max(0,int(x)),max(0,int(y))
        right,bottom=min(w,int(X)+2),min(h,int(Y)+2)
        if right<=left or bottom<=top:continue
        m=poly_mask([p],(right-left,bottom-top),(left,top))
        region=occupied[top:bottom,left:right]
        if (m&region).sum()>.22*m.sum():continue
        contact=(near[top:bottom,left:right]&m).sum()/max(1,m.sum())
        if spatial_hints:
            if l<max(4*t,max(w,h)*.022):continue
            if contact<.025 and item["ends"]<.9:continue
            if item["ends"]<.58:continue
        else:
            if l<max(2*t,max(w,h)*.014) or item["endmean"]<.60:continue
        kept.append(p)
        region|=m
    return kept
