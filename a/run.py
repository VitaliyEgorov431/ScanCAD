from pathlib import Path
O=B=Path('.')
import os,sys,json,time,hashlib,platform
from pathlib import Path
from collections import Counter,defaultdict

import cv2,numpy as np,ezdxf,scipy,skimage
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import audit,experiment,replay,drawing,pipeline
norm=np.linalg.norm
F={'H':'hospital','R':'right','L':'lower','P18':'10624','P19':'p19'}
load=lambda p:experiment.load(B/p)
def js(v):return json.dumps(v,default=lambda x:x.tolist(),ensure_ascii=False)
def save(name,v):(O/name).write_text(js(v),encoding='utf8')
def sha(b):return hashlib.sha256(b).hexdigest()
def line(p,i):return dict(type='LINE',geometry=np.asarray(p,float),source_ids=[i])
def points(e):
 g=e['geometry']
 if e['type']=='ARC':
  c,r,a,s=g
  t=np.linspace(a,a+s,1+int(np.ceil(r*s*2)))
  return c+r*np.column_stack((np.cos(t),-np.sin(t)))
 return np.asarray(g)
def edges(E):
 return np.array([z for e in E for p in [points(e)] for z in zip(p,p[1:])]).reshape(-1,2,2)
flip=[1,-1]
def stats(x):return [len(x),*np.percentile(x,[50,95,100])] if len(x) else [0]

def cross(u,v):return u[...,0]*v[...,1]-u[...,1]*v[...,0]
def unit(v):return v/max(norm(v),1e-12)
def degree(E):return Counter(tuple(q.round(6)) for e in E for q in points(e)[[0,-1]])
def merge(E,guards=(),nodes=False,raw=None,heal=False):
 deg=degree(E);D={i:dict(e,contacts=list(e.get('contacts',[]))) for i,e in enumerate(E)}
 cloud={i:(raw or {}).get(e['source_ids'][0],points(e)) for i,e in D.items() if e['type']=='LINE'}
 review={}
 while True:
  keys=list(cloud)
  if not keys:break
  P=np.vstack([D[i]['geometry'] for i in keys]);pairs=[]
  for a,b in sorted(cKDTree(P).query_pairs(9 if heal else 3)):
   i,j=keys[a//2],keys[b//2]
   if i==j:continue
   x,y,z,w=P[[a^1,a,b,b^1]];u=unit(y-x);v=unit(w-z);gap=norm(z-y)
   junction=max(deg[tuple(y)],deg[tuple(z)])>2
   if junction and not nodes:continue
   if u@v<np.cos(np.deg2rad(2)) or abs(cross(z-y,u))>2 or (z-y)@u<-.01:continue
   if gap and (deg[tuple(y)]>1 or deg[tuple(z)]>1 or abs(cross(z-y,u))>.65):continue
   pairs.append((gap,1-u@v,i,j,x,y,z,w,junction))
  used=set()
  for gap,_,i,j,x,y,z,w,junction in sorted(pairs,key=lambda r:r[:4]):
   if i in used or j in used:continue
   C=np.vstack([cloud[i],cloud[j]]);u=unit(w-x)
   if np.abs(cross(C-x,u)).max()>2:continue
   contacts=D[i]['contacts']+D[j]['contacts']+([y.tolist()] if junction else [])
   if contacts and abs(cross(np.asarray(contacts)-x,u)).max()>1e-6:continue
   ids=D[i]['source_ids']+D[j]['source_ids']
   if gap or junction:
    q=np.linspace(y-u*min(2,norm(y-x)),z+u*min(2,norm(w-z)),max(9,int(gap*3))).round().astype(int)
    q=np.clip(q,0,np.array(gray.shape[::-1])-1)
    missing=np.unique(q[gray[q[:,1],q[:,0]]>=180],axis=0)
    blocked=any(np.any(np.all((q>=box[:2])&(q<=box[2:]),axis=1)) for _,box in guards)
    if blocked or (len(missing) and not (heal and gap and len(missing)<=5 and min(norm(y-x),norm(w-z))>50)):
     if gap:review[tuple(ids)]=dict(type='LINE',geometry=np.array([y,z]),source_ids=ids,reason='opening' if blocked else 'blank')
     continue
   D[i]=dict(type='LINE',geometry=np.array([x,w]),source_ids=ids,contacts=contacts)
   cloud[i]=C;del D[j],cloud[j];used.update([i,j])
  if not used:break
 return list(D.values()),list(review.values())
def chains(ink):
 result=[]
 for p in drawing.paths(drawing.skeletonize(ink)):
  q=cv2.approxPolyDP(p.astype('float32'),1.25,False).reshape(-1,2)
  lookup={tuple(x):i for i,x in enumerate(p)}
  ix=[lookup[tuple(x)] for x in q]
  if len(ix)>1 and ix[0]>=ix[1]:ix[0]=0
  result.append([p[a:b+1] for a,b in zip(ix,ix[1:]) if b>a])
 return result
from .fit import fit_chain,tls,circle
def arcfit(E,parts,guards=()):
 D={e['source_ids'][0]:e for e in E};idx=defaultdict(list)
 for i,e in D.items():idx[tuple(sorted(map(tuple,points(e))))].append(i)
 raw={};new=[];candidates=[]
 for chain in parts:
  ids=[]
  for t in chain:
   t=np.asarray(t,float);k=tuple(sorted(map(tuple,t[[0,-1]])))
   i=idx[k].pop() if idx[k] else None
   ids.append(i)
   if i:raw[i]=t
  for a in range(len(ids)-2):
   for b in range(a+3,min(len(ids),a+22)+1):
    names=ids[a:b]
    if None in names:break
    p=np.vstack([raw[n][:-1] for n in names]+[raw[names[-1]][-1:]])
    if len(p)<35 or norm(p[-1]-p[0])<22:continue
    c,r=circle(p)
    if r<12 or np.max(abs(norm(p-c,axis=1)-r))>3:continue
    candidates.append((len(p),names,p))
 for _,ids,p in sorted(candidates,key=lambda x:-x[0]):
  if not all(i in D for i in ids):continue
  m=fit_chain(p)
  if m['type']!='ARC':continue
  q=points(m).round().astype(int);q=np.clip(q,0,np.array(gray.shape[::-1])-1)
  if np.mean(gray[q[:,1],q[:,0]]<180)<.95:continue
  new.append(dict(m,source_ids=ids))
  for i in ids:del D[i]
 print('raw',len(raw),'candidates',len(candidates),'arcs',len(new))
 return list(D.values())+new,raw
def rings(E):
 adj=defaultdict(list)
 for i,e in enumerate(E):
  for p in points(e):adj[tuple(p)].append(i)
 used=set();result=[]
 for i,e in enumerate(E):
  if i in used:continue
  p=list(map(tuple,points(e)));ids=[i]
  while len(adj[p[-1]])==2 and p[-1]!=p[0]:
   j=next(k for k in adj[p[-1]] if k!=ids[-1])
   if j in ids or j in used:break
   ids.append(j);a,b=map(tuple,points(E[j]));p.append(b if a==p[-1] else a)
  if p[0]==p[-1] and len(ids)>=3:
   used.update(ids);result.append(dict(type='LWPOLYLINE',geometry=np.array(p),source_ids=[s for j in ids for s in E[j]['source_ids']]))
 return result+[e for i,e in enumerate(E) if i not in used]


