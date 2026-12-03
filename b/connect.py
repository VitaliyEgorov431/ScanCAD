from .detail import *
from .method import pairs,sample,strokes
def dirs(e):
 v=e[:,1]-e[:,0];l=norm(v,axis=1)
 return v/l[:,None],l
def snap(im,e):
 u,L=dirs(e);opts=[];dist=[]
 for i,line in enumerate(e):
  for k,a in enumerate(line):
   t=((a-e[:,0])*u).sum(1);d=norm(a-e[:,0]-u*np.clip(t,0,L)[:,None],axis=1)
   d[abs(u@u[i])>.15]=np.inf;dist.append(d.min())
   for j in np.flatnonzero(d<=12):
    s,h=np.linalg.solve(np.stack([u[i],-u[j]],1),e[j,0]-a)
    q=a+s*u[i];r=int(h>L[j]/2);b=e[j,r];move=norm(q-b)
    if abs(s)>min(9,.38*L[i]):continue
    changes=[(i,k)]
    if move<=min(9,.38*L[j]):changes.append((int(j),r))
    elif h<0 or h>L[j]:continue
    if any((sample(im,np.linspace(e[n,m],q,18))<180).mean()<.85 for n,m in changes):continue
    opts.append((abs(s)+min(move,9),changes,q,int(j)))
 out=e.copy();used=set();protected=[];log=[]
 for _,changes,q,j in sorted(opts,key=lambda x:x[0]):
  if used.intersection(changes):continue
  def inside(q,l):return (l[0]-q)@(l[1]-q)<=1e-6
  if len(changes)==1 and not inside(q,out[j]):continue
  valid=True
  for n,m in changes:
   l=out[n].copy();l[m]=q
   if any(a==n and not inside(b,l) for a,b in protected):valid=False
  if not valid:continue
  if len(changes)==1:protected.append((j,q))
  used.update(changes)
  for n,m in changes:out[n,m]=q
  log.append(dict(changes=changes,target=j,q=q))
 return out,dict(nearest_px=dist,bins=np.histogram(dist,[0,1,3,5,9,12,np.inf])[0],moves=log)
def nodes(e):
 out={}
 for i,cc in enumerate(contacts(e)):
  for j,q in cc:
   key=tuple(np.round(q,4));arms=out.setdefault(key,set())
   for v in e[i]-q:
    if norm(v)>1:arms.add(('R' if v[0]>0 else 'L') if abs(v[0])>abs(v[1]) else ('D' if v[1]>0 else 'U'))
 return [(np.array(k),''.join(sorted(v))) for k,v in out.items() if len(v)>=2]
