from . import run as r
from .run import *
def source(im):
 r.gray=im
 drawing.simplify=chains
 drawing.render=lambda path,shape,g:{'drawing':g[0][2]}
 parts=drawing.drawing(im,O);E=[];raw={}
 for chain in parts:
  for p in chain:
   k=str(len(E));E.append(line(p[[0,-1]],k));raw[k]=p
 return E,raw,parts
def prev(E,raw,parts):
 src,_=arcfit(E,parts)
 leaves=[e for e in merge(E,nodes=True,raw=raw)[0] if norm(np.diff(points(e),axis=0))>35]
 A=np.array([points(e) for e in leaves]);good=[]
 if not leaves:return good
 for e in src:
  if e['type']!='ARC':continue
  c,t,a,s=e['geometry'];tips=points(e)[[0,-1]]
  err=np.min([np.maximum(norm(A[:,j]-c,axis=1),norm(A[:,1-j]-q,axis=1)) for j in [0,1] for q in tips],axis=0)
  i=err.argmin()
  if err[i]<=min(18,.14*t) and not set(leaves[i]['source_ids'])&set(e['source_ids']):good.append(dict(e,leaf_ids=leaves[i]['source_ids']))
 return good


from scipy.optimize import least_squares
def assemble(E,raw,parts):
 # Work on whole skeleton paths. Only bridge mutually unique free ends.
 idx={id(p):k for k,p in raw.items()};deg=degree(E)
 paths=[(np.vstack([p[:-1] for p in ch]+[ch[-1][-1:]]),[idx[id(p)] for p in ch]) for ch in parts if ch]
 free=[(i,j,p[::j]) for i,(p,ids) in enumerate(paths) if len(p)>=20 for j in (1,-1) if deg[tuple(p[::j][0])]==1]
 links=defaultdict(list)
 for a,(i,j,p) in enumerate(free):
  for k,l,q in free[:a]:
   gap=q[0]-p[0]
   if i==k or not 0<norm(gap)<=18:continue
   u=unit(p[2]-p[14]);v=unit(q[14]-q[2])
   if min(u@unit(gap),v@unit(gap),u@v)<.82 or abs(cross(gap,unit(u+v)))>3.5:continue
   links[i,j].append((k,l));links[k,l].append((i,j))
 leaves=defaultdict(list)
 for e in merge(E,nodes=True,raw=raw)[0]:
  a,b=points(e)
  if norm(a-b)>35:
   leaves[tuple(a)].append((b,e));leaves[tuple(b)].append((a,e))
 accepted=[];used=set()
 for i,(seq,keys) in enumerate(paths):
  for j in [1,-1]:
   if i in used or tuple(seq[::j][0]) not in leaves:continue
   p=seq[::j];ids=keys[::j];group=[i];gaps=[];k,l=i,j
   while len(links[k,-l])==1 and len(group)<5:
    n,d=links[k,-l][0]
    if n in group or n in used or len(links[n,d])!=1:break
    q,names=paths[n];q=q[::d];gaps.append([p[-1],q[0]])
    p=np.vstack([p,q]);ids=ids+names[::d];group.append(n);k,l=n,d
   tip,end=p[[0,-1]]
   if len(ids)<4 or len(p)<55 or deg[tuple(end)]<2 or norm(tip-end)<45:continue
   c,t=circle(p[:-4])
   if max(abs(norm(p[:-4]-c,axis=1)-t))>4:continue
   cand=[(norm(h-c),e) for h,e in leaves[tuple(tip)] if not set(ids)&set(e['source_ids'])]
   if not cand:continue
   err,leaf=min(cand,key=lambda z:z[0])
   if err>min(18,.14*t):continue
   def fit(q):
    return least_squares(lambda z:norm(q-z,axis=1)-norm(tip-z),c,loss='soft_l1').x
   c=fit(p[:-4]);t=norm(tip-c)
   drift=max(norm(fit(q)-c) for q in [p[15:-4],p[:-19]])
   new=c+t*unit(end-c);move=norm(new-end)
   angles=np.unwrap(np.arctan2(c[1]-p[:,1],p[:,0]-c[0]));s=abs(angles[-1]-angles[0])
   if move>6 or drift>max(3,.10*t) or not .65<s<3.6 or t*(abs(np.diff(angles)).sum()-s)>7:continue
   resid=abs(norm(p[:-4]-c,axis=1)-t)
   if np.mean(resid**2)>1.3 or max(resid)>3:continue
   e=dict(type='ARC',geometry=[c,t,min(angles[0],angles[-1]),s],source_ids=ids,leaf_ids=leaf['source_ids'],gaps=gaps,old_node=end,new_node=new,tip=tip,center_drift=drift)
   q=points(e).round().astype(int);q=np.clip(q,0,np.array(r.gray.shape[::-1])-1)
   support=np.mean(r.gray[q[:,1],q[:,0]]<180)
   if support<.86:continue
   e['support']=support;accepted.append(e);used.update(group)
 return accepted
def compose(E,raw,arcs,adjust=False):
 used={k for e in arcs for k in e['source_ids']}
 moves={tuple(e['old_node']):e['new_node'] for e in arcs} if adjust else {}
 keep=[]
 for e in E:
  if e['source_ids'][0] in used:continue
  p=points(e);q=np.array([moves.get(tuple(t),t) for t in p])
  if norm(q-p)>1e-6:e=dict(e,geometry=q,original=p)
  keep.append(e)
 return merge(keep+arcs,nodes=True,raw=raw)[0]
def clipped(im,arcs,width,pos=.5):
 out=im.copy()
 for e in arcs:
  p=points(e);q=p[int(len(p)*pos)];u=unit(q-e['geometry'][0])
  cv2.line(out,tuple(np.rint(q-8*u).astype(int)),tuple(np.rint(q+8*u).astype(int)),255,width)
 return out
def trial(f,im):
 E,raw,parts=source(im)
 old=prev(E,raw,parts);new=assemble(E,raw,parts)
 export(f+'_B0_AUTO',{'DRAWING':E})
 export(f+'_BEFORE_AUTO',{'DRAWING':compose(E,raw,old)})
 # Isolate endpoint correction from bridging.
 for name,A in [('SINGLE',[e for e in new if not e['gaps']]),('AFTER',new)]:
  export(f+'_'+name+'_AUTO',{'DRAWING':compose(E,raw,A,True)})
 print(f,'old/new/joined',len(old),len(new),sum(bool(e['gaps']) for e in new))
 return old

def offset(im,arcs,amount,pos=.5):
 # Shift one half radially near the cut, taper to zero at the terminal.
 out=clipped(im,arcs,6,pos)
 for e in arcs:
  c,t,a,s=e['geometry'];p=points(e);x,y=p.min(0).astype(int)-18;X,Y=p.max(0).astype(int)+19
  yy,xx=np.mgrid[y:Y,x:X];d=np.stack([xx,yy],-1)-c;radius=norm(d,axis=-1)
  frac=((np.arctan2(-d[:,:,1],d[:,:,0])-a)%(2*np.pi))/s
  move=amount*np.clip((.92-frac)/.3,0,1)*((frac>pos)&(abs(radius-t)<15))
  coords=np.rint(d+c-d*move[:,:,None]/np.maximum(1,radius[:,:,None])).astype(int)
  out[y:Y,x:X]=out[coords[:,:,1],coords[:,:,0]]
 return out


def jumps(e,raw):
 c,t,a,s=e['geometry']
 q=np.unique(np.vstack([raw[k] for k in e['source_ids']]),axis=0)
 resid=norm(q-c,axis=1)-t;out=[]
 for x,y in e['gaps']:
  mid=(x+y)/2;u=unit(mid-c)
  z=t*np.arctan2(cross(u,q-c),(q-c)@u)
  sel=(abs(z)>norm(y-x)/2+3)&(abs(z)<31)
  v=z[sel];A=np.column_stack([np.ones(len(v)),v,v>0])
  if min(sum(v<0),sum(v>0))<9:out.append(None);continue
  out.append(abs(np.linalg.lstsq(A,resid[sel],rcond=None)[0][-1]))
 return out

