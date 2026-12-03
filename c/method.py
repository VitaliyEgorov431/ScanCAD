from .base import *
from scipy.spatial import cKDTree
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def sample(a):return np.linspace(*a,max(2,int(np.ceil(norm(a[1]-a[0])))+1))
def read(d,p):
 x,y=np.rint(p).astype(int).T
 return d[y.clip(0,d.shape[0]-1),x.clip(0,d.shape[1]-1)]
def merge(A,ids):
 edges={i:(l,[ids[i]],l) for i,l in enumerate(A) if norm(l[1]-l[0])>0}
 nodes=collections.defaultdict(set)
 for i,(l,_,_) in edges.items():
  for p in l:nodes[tuple(p)].add(i)
 for p,adj in sorted(nodes.items()):
  for i in sorted(adj.copy()):
   if i not in adj:continue
   a,s,u=edges[i];x=a[int(np.array_equal(a[0],p))]
   for j in sorted(adj-{i}):
    b,t,v=edges[j];y=b[int(np.array_equal(b[0],p))]
    if (x-p)@(y-p)>=0:continue
    w=np.vstack((u,v))
    if abs(cross(w-x,y-x)).max()>norm(y-x)*(0.9 if len(adj)==2 else 1e-7):continue
    if abs(cross(x-p,y-p))>.12*norm(x-p)*norm(y-p):continue
    edges[i]=(np.array([x,y]),s+t,w);del edges[j]
    nodes[tuple(y)].remove(j);nodes[tuple(y)].add(i);adj.difference_update([i,j]);break
 return [(a,s) for a,s,_ in edges.values()]
def geometry(A):
 v=A[:,1]-A[:,0];L=norm(v);return v/L[:,None],L
def graph(A,margin=0):
 U,L=geometry(A);out=[[] for _ in A];opts=[]
 for i,(a,b) in enumerate(A):
  h=A[:,0]-a;den=cross(U[i],U);ok=abs(den)>1e-7
  t=cross(h,U)/np.where(ok,den,1);s=cross(h,U[i])/np.where(ok,den,1)
  e=np.maximum(-t,t-L[i]);g=np.maximum(-s,s-L)
  for j in np.flatnonzero(ok&(np.arange(len(A))>i)&(e<=margin+1e-6)&(g<=margin+1e-6)):
   p=a+t[j]*U[i];ends=[(k,int(z>L[k]/2)) for k,z,d in [(i,t[j],e[j]),(j,s[j],g[j])] if d>=-1e-6]
   typ=['X','T','L'][len(ends)]
   if max(e[j],g[j])<=1e-6:
    out[i].append([j,typ,p]);out[j].append([i,typ,p])
   elif abs(den[j])>.35:
    moves=[(k,n) for k,n in ends if norm(A[k,n]-p)>1e-6]
    opts.append(dict(pair=[i,j],point=p,moves=moves,type=typ,angle=abs(den[j])))
  for j in np.flatnonzero((~ok)&(abs(cross(h,U[i]))<1e-6)&(np.arange(len(A))>i)):
   lo,hi=sorted((A[j]-a)@U[i]);lo=max(0,lo);hi=min(L[i],hi)
   if hi>=lo-1e-6:
    p=a+lo*U[i];typ='overlap' if hi-lo>1e-6 else 'straight'
    out[i].append([j,typ,p]);out[j].append([i,typ,p])
 return out,opts
def opnear(l,markers):
 return [k for k,(_,a) in enumerate(markers) if np.min(norm(l[:,None]-a))<=12]
def pool(f,folder,im):
 name='early-auto' if f=='H' else 'solid-auto'
 raw,markers=svg(folder/(name+'.svg'))
 rows=merge(raw,[name+':'+str(i) for i in range(len(raw))]);n=len(rows)
 if f=='H':
  d=distance(mask(im.shape,raw));draw,_=svg(folder/'drawing.svg')
  for a,s in merge(draw,['drawing:'+str(i) for i in range(len(draw))]):
   if norm(a[1]-a[0])>=32 and (read(d,sample(a))<=3).mean()<.12:rows.append((a,s))
 A=np.array([a for a,s in rows]);U,L=geometry(A)
 ink=distance(im<180);C,opts=graph(A,6)
 data=[]
 for i,(a,src) in enumerate(rows):
  rel=A-a[0];z=rel@U[i];off=cross(rel,U[i]);wid=abs(off.mean(1))
  overlap=np.minimum(L[i],z.max(1))-np.maximum(0,z.min(1))
  partners=np.flatnonzero((wid>=5)&(wid<=85)&(np.ptp(off,axis=1)<=3)&(overlap>=.55*L[i])&(abs(U@U[i])>.995))
  pairs=sorted([[int(j),wid[j],np.ptp(off[j]),overlap[j]/L[i]] for j in partners],key=lambda r:(-r[3],r[1]))
  support=read(ink,sample(a))
  data.append(dict(id=i,geometry=a,source_ids=src,pairs=pairs,support=(support<=2).mean(),ink_p95=np.percentile(support,95),uncertainty='pair hypotheses only',anchor=i<n))
 for o in opts:
  p=o['point'];samples=np.concatenate([sample([A[k,j],p]) for k,j in o['moves']])
  o.update(support=(read(ink,samples)<=2).mean(),cost=sum(norm(A[k,j]-p) for k,j in o['moves']))
 return dict(elements=data,options=opts,markers=markers,contacts=C)
def blocks(l,markers):
 a,b=l;v=b-a
 for _,g in markers:
  x,y=np.asarray(g);u=y-x;length=norm(u)
  if not length:continue
  u=u/length
  if abs(v@u)<.9*norm(v) or min(abs(cross(l-x,u)))>12:continue
  t=(l-x)@u
  if min(t)<length-4 and max(t)>4:return True
 return False
def choose(f,P,markers,mode,reverse=False,veto=set()):
 D=P['elements'];A=np.array([r['geometry'] for r in D]);U,L=geometry(A)
 C=P['contacts'];active={i for i,r in enumerate(D) if r['anchor']}
 if f=='H':
  for i,r in enumerate(D):
   if r['anchor'] or r['support']<.9 or not r['pairs'] or blocks(A[i],markers):continue
   bonus=0
   if mode not in ['local','snap']:
    bonus=70*any(D[j]['anchor'] for j,*_ in r['pairs'])+55*any(D[j]['anchor'] for j,*_ in C[i])
   if mode=="raygate" and not P["faces"][i]["continued"]:bonus=0
   if L[i]+bonus>=160 and ('line',i) not in veto:active.add(i)
 elif mode not in ['local','snap']:
  from .faces import select
  active,_=select(P,markers,mode)
 used=set();selected=[]
 if mode not in ['local','group']:
  ranked=[]
  for idx,o in enumerate(P['options']):
   if not set(o['pair'])<=active or ('node',idx) in veto:continue
   if any(any(j in active and norm(p-A[k,end])<1e-5 for j,_,p in C[k]) or blocks(np.array([A[k,end],o['point']]),markers) for k,end in o['moves']):continue
   gain=3*o['support']+.5*o['angle']-.24*o['cost']-1
   if gain>0:ranked.append((-gain,idx))
  for _,idx in sorted(ranked,reverse=reverse):
   o=P['options'][idx]
   if used.intersection(o['pair']):continue
   used.update(o['pair']);selected.append(idx)
   for k,end in o['moves']:A[k,end]=o['point']
 ids=sorted(active)
 return ids,A[ids],selected

