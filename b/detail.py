from .base import *
from scipy.optimize import linear_sum_assignment
def clip(l,low,high):
 a,b=l;v=b-a;s,t=0,1
 for i in range(2):
  if abs(v[i])<1e-8:
   if not low[i]<=a[i]<=high[i]:return
  else:
   x,y=sorted([(low[i]-a[i])/v[i],(high[i]-a[i])/v[i]])
   s=max(s,x);t=min(t,y)
 if (t-s)*norm(v)>.01:return np.array([a+v*s,a+v*t])
def detail(f,rows):
 rr=load(folder(f)/'reference.json');w,h=rr['size']
 m=np.zeros((h,w),np.uint8)
 for a,b,c,d in rr['wall_rects']:m[b:d,a:c]=1
 gold=[]
 for c in cv.findContours(m,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
  q=cv.approxPolyDP(c,1.1,True).reshape(-1,2)+256
  gold.extend(zip(q,np.roll(q,-1,axis=0)))
 low=np.array([268,268]);high=np.array([w,h])+243
 def crop(e):return np.array([q for l in e if (q:=clip(np.array(l),low,high)) is not None])
 G=crop(gold);E=crop([r['geometry'] for r in rows if r['type']=='face'])
 C=contacts(G);D=contacts(E)
 err=norm(G[:,None]-E,axis=-1);rev=norm(G[:,None]-E[:,::-1],axis=-1)
 cost=np.minimum(err.max(-1),rev.max(-1));res=dict(gold=G,pred=E)
 for tol in [3,5]:
  I,J=linear_sum_assignment(cost+1e6*(cost>tol));ix={int(i):int(j) for i,j in zip(I,J) if cost[i,j]<=tol}
  ends=[];cross=[];broken=[];total=0;over=[]
  for i,(a,b) in enumerate(G):
   u=(b-a)/norm(b-a);n=np.array([-u[1],u[0]])
   if i in ix:
    j=ix[i];ends.extend(min([err[i,j],rev[i,j]],key=max));cross.append(max(abs((E[j]-a)@n)))
   t=(E-a)@u;v=E[:,1]-E[:,0]
   over.append((abs(v@u)>.98*norm(v,axis=1))&(abs((E-a)@n).max(1)<=tol)&(np.minimum(t.max(1),norm(b-a))-np.maximum(t.min(1),0)>tol))
   for k,q in C[i]:
    if k<=i:continue
    total+=1
    if i not in ix or k not in ix or not any(j==ix[k] and norm(np.subtract(r,q))<=tol for j,r in D[ix[i]]):broken.append([i,k,q])
  over=np.array(over)
  res[str(tol)]=dict(matched=ix,miss=len(G)-len(ix),extra=len(E)-len(ix),split=int(sum(over.sum(1)>1)),merge=int(sum(over.sum(0)>1)),ends=stats(ends),cross=stats(cross),joints=total,unverified=broken)
 widths=[]
 for r in rows:
  if r['type']!='wall':continue
  z=r['geometry'];axis=clip(np.array(z['axis']),low,high)
  if axis is None:continue
  tr=abs(z['direction'][1])>.98
  if not tr and abs(z['direction'][0])<.98:continue
  x,y=np.rint(axis.mean(0)-256).astype(int)
  line,pos=(m[y],x) if tr else (m[:,x],y)
  for s,t in p.rules.runs(line):
   if s<=pos<t and s>0 and t<len(line):
    widths.append(dict(id=r['id'],at=[x+256,y+256],gold=t-s-1,pred=z['width'],error=abs(z['width']-(t-s-1))))
 res.update(widths=widths,width_stats=stats([x['error'] for x in widths]))
 return res
def rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
