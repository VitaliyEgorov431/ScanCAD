from .test import *
from .find import ink,sample,detect,im
r.gray=im
def trace():
 bw=(im<185).astype('uint8')
 thick=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
 n,l,st,_=cv2.connectedComponentsWithStats(thick);keep=st[:,4]>=95;keep[0]=False
 thick=keep[l].astype('uint8')
 E=[]
 for contour in cv2.findContours(thick,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
  p=cv2.approxPolyDP(contour,1.4,True).reshape(-1,2)
  if len(p)<3:continue
  for a,b in zip(p,np.roll(p,-1,axis=0)):E.append(dict(line([a,b],'solid'+str(len(E))),kind='solid'))
 thin=(im<205)&(cv2.dilate(thick,np.ones((3,3),np.uint8))==0)
 for ch in chains(thin):
  for p in ch:E.append(dict(line(p[[0,-1]],'pen'+str(len(E))),kind='pen'))
 return E
def door(h):
 c=np.asarray(h['c']);R=h['R'];U=np.diag(h['d']);L=np.asarray(h['L'])
 scores=[]
 for j,(u,v) in enumerate([U,U[::-1]]):
  p=c+L[j,0]*v+np.linspace(.14,.83,45)[:,None]*R*u
  parallel=max(sample(p+z*v).mean() for z in range(-16,17) if abs(z)>=6)
  scores.append(L[j,1]-.55*parallel+.1*L[j,2])
 j=int(np.argmax(scores));u,v=U[j],U[1-j];x=L[j,0];y=L[1-j,0]
 # no closed frame: scan back from open leaf to its root
 if L[1-j,1]<.60:
  t=np.arange(-.20*R,.38*R)
  q=c+x*v+t[:,None]*u
  s=sample(q[:,None,:]+np.arange(-1,2)[None,:,None]*v).max(1)
  on=np.where(np.convolve((s>.12).astype(float),np.ones(6),'valid')>=5)[0]
  if len(on):y=t[on[0]]+1
 tip=c+x*v+np.sqrt(R**2-x*x)*u
 end=c+y*u+np.sqrt(R**2-y*y)*v
 hinge=c+x*v+y*u
 return dict(c=c,R=R,tip=tip,end=end,hinge=hinge,axis=j,scores=scores)
def arc(c,tip,end):
 a,b=np.arctan2(*((np.array([tip,end])-c)*flip).T[::-1])
 if (b-a)%(2*np.pi)>np.pi:a,b=b,a
 return dict(type='ARC',geometry=[c,norm(tip-c),a,(b-a)%(2*np.pi)])
def identify(E,doors):
 P=np.asarray([points(e) for e in E]);a,b=P.transpose(1,0,2);v=b-a
 v/=np.maximum(norm(v,axis=1),1e-9)[:,None];mid=(a+b)/2
 used=np.array([e['kind']=='solid' for e in E]);idx=set()
 for i,d in enumerate(doors):
  c,t,h,k=d['c'],d['tip'],d['hinge'],d['end']
  q=points(arc(c,t,k));tree=cKDTree(q)
  ok=(tree.query(P)[0].max(1)<=3.3)&(abs(((mid-c)*v).sum(1))<.52*d['R'])&~used
  ids=np.where(ok)[0];used|=ok;d['arc_ids']=[E[j]['source_ids'][0] for j in ids];idx.update(ids)
  u=unit(t-h);s=(P-h)@u
  ok=(abs(cross(P-h,u)).max(1)<=2.6)&(s.min(1)>=-4)&(s.max(1)<=norm(t-h)+4)&(abs(v@u)>.89)&~used
  ids=np.where(ok)[0];used|=ok;d['leaf_ids']=[E[j]['source_ids'][0] for j in ids];idx.update(ids)
 return [e for j,e in enumerate(E) if j not in idx]
def anchors(K,doors,limit=6):
 adj=defaultdict(list)
 for e in K:
  for x in points(e):adj[tuple(x)].append(e)
 taken=set()
 for d in doors:
  t=d['end']
  options=[(norm(t-x),x) for x,ls in adj.items() if x not in taken and norm(t-x)<=limit and any(norm(np.diff(points(e),axis=0))>=6 for e in ls)]
  d['node']=None
  if options:
   _,x=min(options);taken.add(x);d['node']=np.array(x)
   d['incident']=[e['source_ids'][0] for e in adj[x]]
def build(K,doors,mode):
 moves={};arcs=[]
 for i,d in enumerate(doors):
  c,t,k,h,n=[d[j] for j in ['c','tip','end','hinge','node']]
  if n is not None:
   if mode=='PIN':
    k=n;u=unit(k-t);c=c+(((k+t)/2-c)@u)*u
   if mode=='MOVE':moves[tuple(n)]=k
  arcs.extend([dict(arc(c,t,k),source_ids=d['arc_ids'],candidate=i,kind='arc',tip=t,jamb=k,old_node=n),dict(type='LINE',geometry=np.array([t,h]),source_ids=d['leaf_ids'],candidate=i,kind='leaf')])
 rest=[dict(e,geometry=np.array([moves.get(tuple(x),x) for x in points(e)])) for e in K]
 return rest+arcs
def experiment02(H):
 E=trace();doors=[door(h) for h in H if h['strength']>=.45]
 K=identify(E,doors);anchors(K,doors)
 return E,K,doors

def refine(d,h,E):
 c,R=d['c'],d['R'];j=d['axis'];u,v=np.diag(h['d'])[[j,1-j]];x=(d['hinge']-c)@v;y=(d['hinge']-c)@u
 p=c+np.linspace(.15,.8,50)[:,None]*R*u
 z=np.arange(-.24*R,.24*R,.5)
 V=sample(p+z[:,None,None]*v).mean(1)
 d['uncertain']=False
 thick=np.where((V>.45)&(abs(z-x)<16))[0]
 if len(thick) and np.count_nonzero((V>.78)&(abs(z-x)<9))>=14:
  x=z[thick].max();d['uncertain']=True
 if h['L'][1-j][1]<.60:
  opts=[]
  for e in E:
   if e['kind']!='solid':continue
   a,b=points(e);edge=b-a;mid=(a+b)/2
   if 6<=norm(edge)<=.45*R and abs(unit(edge)@u)>.93 and norm(mid-c-R*v)<.24*R:
    opts.append((norm(mid-c-R*v),max((a-c)@u,(b-c)@u)))
  if opts:
   candidate=min(opts)[1]
   # avoid traversing a solid at leaf root
   q=c+np.linspace(y,candidate,21)[:,None]*u+x*v
   if d['uncertain'] or max(sample(q+3*v).mean(),sample(q-3*v).mean())>.35:
    y=candidate-1.5
 d.update(tip=c+x*v+np.sqrt(R**2-x*x)*u,end=c+y*u+np.sqrt(R**2-y*y)*v,hinge=c+x*v+y*u)
def refined(H):
 E=trace();doors=[]
 for h in H:
  if h['strength']<.45:continue
  d=door(h);refine(d,h,E);doors.append(d)
 K=identify(E,doors);anchors(K,doors)
 return E,K,doors



def fixed():
 E,K,D=refined(detect())
 A=[d for d in D if d['node'] is not None and norm(d['node']-d['end'])<=2 and not d['uncertain']]
 Bads=[d for d in D if all(d is not a for a in A)]
 K=identify(E,A)
 F0=build(K,A,'PIN');L=np.array([points(e) for e in K])
 for e in F0:
  if e.get('kind')!='leaf':continue
  p=points(e)[1];a=L[:,0];v=L[:,1]-a
  q=a+np.clip(((p-a)*v).sum(1)/np.maximum(1e-9,(v*v).sum(1)),0,1)[:,None]*v
  j=norm(q-p,axis=1).argmin()
  if norm(q[j]-p)<=2:
   e['geometry'][1]=q[j];e['contacts']=[q[j]];e['frame_id']=K[j]['source_ids'][0]
   F0[j]['contacts']=[q[j]]
 return F0,build([],Bads,'FREE'),D
