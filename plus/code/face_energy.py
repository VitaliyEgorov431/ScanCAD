"""Local face scoring. Ported from work/goal/agents/compare_shapes.py and shape_writer.geometry."""
import numpy as np
import cv2
from shapely.geometry import Polygon

GATE=.035


def signed_probe(field,points):
    a,b=np.rint(points).astype(int).T
    return field[b.clip(0,field.shape[0]-1),a.clip(0,field.shape[1]-1)]


def face_support(ink,edge,a,b,n,thickness):
    # n points toward the wall interior. A filled facade or a ruled double wall
    # should both have a transition from background to dark ink at their face.
    p=a+np.linspace(.055,.945,83)[:,None]*(b-a)
    step=float(np.clip(thickness*.13,1.3,4))
    center=signed_probe(ink,p)
    out=signed_probe(ink,p-step*n)
    inside=signed_probe(ink,p+step*n)
    ink_support=np.maximum(center,inside)
    quality=.47*np.maximum(0,ink_support-out)+.43*signed_probe(edge,p)+.10*ink_support
    return float(quality.mean())


def metrics(xy,ink,edge):
    xy=np.array(xy,dtype=float)
    q=xy.mean(axis=0)
    values=[]
    lengths=[]
    for a,b in zip(xy,np.roll(xy,-1,axis=0)):
        dr=b-a;length=np.linalg.norm(dr)
        if length<1.e-6:continue
        n=np.array([-dr[1],dr[0]])/length
        if (q-a)@n<0:n=-n
        values.append(face_support(ink,edge,a,b,n,2*abs((q-a)@n)))
        lengths.append(length)
    return float(np.average(values,weights=lengths)) if values else 0.


def fit(poly,ink,edge):
    rect=poly.minimum_rotated_rectangle
    xy=np.array(rect.exterior.coords[:4])
    v=np.roll(xy,-1,axis=0)-xy
    lengths=np.linalg.norm(v,axis=1)
    L,t=lengths.max(),lengths.min()
    if L<38 or L<2.8*t or t<3 or poly.area/rect.area<.67:return None
    axis=v[np.argmax(lengths)]/L
    if min(abs(axis))<.035:
        axis=np.rint(axis)
    normal=np.array([-axis[1],axis[0]])
    orig=np.asarray(poly.exterior.coords)
    # Use robust face percentiles to limit small protrusions on a noisy prediction.
    a,c=np.percentile(orig@axis,[1,99]);l,r=np.percentile(orig@normal,[5,95])
    def quad(a,c,l,r):
        return np.array([axis*a+normal*l,axis*c+normal*l,axis*c+normal*r,axis*a+normal*r])
    nominal=quad(a,c,l,r)
    def optimize(start,end,n,limit):
        candidates=[]
        for move in np.arange(-limit,limit+.1,.5):
            value=face_support(ink,edge,start+n*move,end+n*move,n,t)
            candidates.append((value-.045*abs(move)/limit,-abs(move),move))
        return max(candidates)[2]
    lateral=np.clip(round(t*.31),1,14)
    terminal=np.clip(round(t*.7),2,25)
    low=l+optimize(nominal[0],nominal[1],normal,lateral)
    high=r-optimize(nominal[2],nominal[3],-normal,lateral)
    if high-low<t*.58:return None
    sides=quad(a,c,low,high)
    near=a+optimize(sides[0],sides[3],axis,terminal)
    far=c-optimize(sides[1],sides[2],-axis,terminal)
    fitted=quad(near,far,low,high)
    return nominal,fitted


def refine(gray,shapes):
    """Same .035 acceptance margin used in the independent agent-geometry branch."""
    ink=(255-gray).astype(np.float32)/255
    edge=np.exp(-cv2.distanceTransform((cv2.Canny(gray,50,150)==0).astype(np.uint8),
                                     cv2.DIST_L2,5)**2/5.)
    refined=[]
    counts=dict(energy_nominal=0,energy_fitted=0,energy_considered=0)
    for poly in shapes:
        if poly.interiors or poly.area<4:
            refined.append(poly)
            continue
        alternative=fit(poly,ink,edge)
        if alternative is None:
            refined.append(poly)
            continue
        nominal,fitted=alternative
        b,c=Polygon(nominal),Polygon(fitted)
        if not b.is_valid or not c.is_valid or min(b.area,c.area)<=1:
            refined.append(poly)
            continue
        iou=poly.intersection(c).area/poly.union(c).area
        if not .65<=iou<=.995:
            refined.append(poly)
            continue
        counts["energy_considered"]+=1
        score=[metrics(v,ink,edge) for v in (poly.exterior.coords[:-1],nominal,fitted)]
        choose=int(np.argmax(score)) if max(score)-score[0]>=GATE else 0
        if choose:
            counts["energy_nominal" if choose==1 else "energy_fitted"]+=1
        refined.append((poly,b,c)[choose])
    return refined,counts
