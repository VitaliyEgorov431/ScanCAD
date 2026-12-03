from .base import *
def filled(im):
 _,m=solid.filled(im)
 _,lab,s,_=cv.connectedComponentsWithStats(m)
 m[(s[:,2:4].max(1)<32)[lab]]=0
 edges=[]
 for c in cv.findContours(m,cv.RETR_LIST,cv.CHAIN_APPROX_NONE)[0]:
  q=cv.approxPolyDP(c,2.,True).reshape(-1,2).astype(float)
  if len(q)<3:continue
  pts=c.reshape(-1,2);lines=[]
  for a,b in zip(q,np.roll(q,-1,axis=0)):
   L=norm(b-a);u=(b-a)/L;n=np.array([-u[1],u[0]])
   t=(pts-a)@u;v=(pts-a)@n;ok=(t>1)&(t<L-1)&(abs(v)<2.1)
   if ok.sum()>=4:
    if abs((b-a)).min()<=1 and L>=7:
     n=np.round(n);x=np.median(pts[ok]@n)
    else:
     slope,h=np.polyfit(t[ok],v[ok],1);n=n-slope*u;x=a@n+h
   else:x=a@n
   lines.append((n,x))
  for i,a in enumerate(q):
   A,b=zip(lines[i-1],lines[i])
   if abs(np.linalg.det(A))>.12:
    r=np.linalg.solve(A,b)
    if norm(r-a)<=2.5:q[i]=r
  edges.extend((a,b) for a,b in zip(q,np.roll(q,-1,axis=0)) if norm(a-b)>1e-6)
 return np.array(edges,float).reshape(-1,2,2),m
def strokes(im):
 out=[]
 for tr in [False,True]:
  m=((im.T if tr else im)<180).astype('uint8')
  m=cv.morphologyEx(m,cv.MORPH_OPEN,np.ones((1,41),np.uint8))
  _,lab,st,_=cv.connectedComponentsWithStats(m)
  for i,(x,y,w,h,area) in enumerate(st[1:],1):
   if h>w*.18+12 or area/w<3:continue
   yy,xx=np.where(lab[y:y+h,x:x+w]==i)
   count=np.bincount(xx);mid=np.bincount(xx,weights=yy)/count
   t=np.arange(w);ok=abs(count-np.median(count))<=2
   if ok.sum()<15:continue
   fit=np.polyfit(t[ok],mid[ok],1)
   if np.median(abs(mid-np.polyval(fit,t)))>2:continue
   q=np.array([[x,y+fit[1]],[x+w-1,y+np.polyval(fit,w-1)]])
   out.append(q[:,::-1] if tr else q)
 return np.array(out).reshape(-1,2,2)
def sample(im,xy):
 x,y=np.moveaxis(np.rint(xy).astype(int),-1,0)
 return im[y.clip(0,im.shape[0]-1),x.clip(0,im.shape[1]-1)]
def pairs(im,e,stroke=False,nearest=False,hint=None):
 L=norm(e[:,1]-e[:,0],axis=1);U=(e[:,1]-e[:,0])/np.maximum(L[:,None],1e-8)
 proposals=[];options=[[] for i in e]
 for i,(a,b) in enumerate(e):
  if L[i]<12:continue
  u=U[i];n=np.array([-u[1],u[0]]);t=(e-a)@u
  lo=np.maximum(0,t.min(1));hi=np.minimum(L[i],t.max(1))
  delta=(e.mean(1)-a)@n
  good=(np.arange(len(e))>i)&(abs(U@u)>.998)&(hi-lo>=12)&(abs(delta)<(155 if stroke else 95))
  for j in np.flatnonzero(good):
   bounds=np.array([lo[j],hi[j]]);A=a+bounds[:,None]*u
   B=e[j,0]+((bounds-t[j,0])/(U[j]@u))[:,None]*U[j]
   widths=(B-A)@n
   if widths.prod()<=0:continue
   w=abs(widths.mean());length=hi[j]-lo[j]
   if w<5 or length<.85*w:continue
   N=n*np.sign(widths[0]);steps=np.linspace(0,1,min(96,int(length)+1))[:,None]
   X=A[0]+steps*(A[1]-A[0]);Y=B[0]+steps*(B[1]-B[0])
   ext=9 if stroke else 3
   outside=np.mean(sample(im,np.stack([X-N*ext,Y+N*ext]))>=205)
   profiles=sample(im,X[:,None]+(Y-X)[:,None]*np.linspace(.2,.8,17)[None,:,None])<205
   density=profiles.mean();seq=(profiles.mean(1)>.85).mean()
   caps=profiles[[0,-1]].mean(1)
   rad=9 if stroke else 3;offs=np.arange(-rad,rad+1)
   raw=[sample(im,F[:,None]+offs[None,:,None]*D) for F,D in [(X,N),(Y,-N)]]
   def measure(th):
    shifts=[];pens=[];valid=np.ones(len(X),bool)
    for r in raw:
     ink=r<th
     if stroke:
      left=np.cumprod(ink[:,rad::-1],1).sum(1).astype(float)-1
      right=np.cumprod(ink[:,rad:],1).sum(1).astype(float)-1
      valid &= (left>=0)&(left<rad)&(right<rad)
      shifts.append((right-left)/2);pens.append(np.median(left+right+1))
     else:
      valid &= (~ink[:,0])&ink[:,-1]
      shifts.append(ink.argmax(1)-rad)
    v=(norm(Y-X,axis=1)-sum(shifts).astype(float))[valid]
    return (np.percentile(v,[5,50,95]) if len(v) else None),valid,pens
   q,valid,pen=measure(205);support=valid.mean()
   stable=max(0,1-abs(widths[0]-widths[1])/max(4,w*.2))
   style='fill'
   if stroke:
    hatch=.025<density<.35 and (profiles.any(1)).mean()>.27
    style='hatch?' if hatch else 'double'
    strength=np.clip((min(pen)-2)/6,0,1)
    val=.24*support+.20*strength+.19*hatch+.12*outside+.10*stable+.09*min(1,length/(3*w))+.06*caps.mean()
    if min(pen)<4 or w<15 or density>.45:val*=.45
   else:val=.36*seq+.24*support+.14*outside+.12*stable+.08*density+.06*caps.mean()
   if hint is not None:val=.85*val+.15*np.mean(sample(hint,np.stack([X,Y])))
   threshold=.665 if stroke else .70
   rank=-w if nearest else val
   z=dict(ids=[i,int(j)],faces=[A,B],axis=(A+B)/2,direction=u,interval=[0,length],offsets=[-w/2,w/2],caps=np.stack([A,B],1),cap_ink=caps,width=w,profile205=q,profile170=measure(170)[0],unsupported=1-support,unsupported_samples=np.flatnonzero(~valid),samples=len(X),style=style,score=val,density=density,outside=outside,pen=pen,stable=stable)
   proposals.append((rank,z,nearest or val>=threshold))
 used=[[] for i in e];accepted=[]
 for rank,z,ok in sorted(proposals,key=lambda r:-r[0]):
  ranges=[sorted((l-e[i,0])@U[i]) for i,l in zip(z['ids'],z['faces'])]
  conflict=any(min(b,d)-max(a,c)>2 for i,(a,b) in zip(z['ids'],ranges) for c,d in used[i])
  reason='low_support' if not ok else 'overlap' if conflict else 'accepted'
  for i in z['ids']:
   if len(options[i])<3 or reason=='accepted':options[i].append(dict(pair=z['ids'],width=z['width'],score=z['score'],reason=reason,density=z['density'],style=z['style']))
  if reason=='accepted':
   accepted.append(z)
   for i,r in zip(z['ids'],ranges):used[i].append(r)
 keep=np.array([bool(x) for x in used],bool) if stroke else np.ones(len(e),bool)
 remap=np.cumsum(keep)-1
 for z in accepted:z['source']=z['ids'];z['ids']=[int(remap[i]) for i in z['ids']]
 return e[keep],accepted,e[~keep],dict(edges=e,options=options,kept=np.flatnonzero(keep))
def gaps(im,m):
 out=[];rejected=[]
 for typ,box in solid.gaps(im,m):
  l=np.array(p.interval(box));tr=l[0,0]==l[1,0]
  M=m.T if tr else m;I=im.T if tr else im
  (a,y),(b,_)= (l[:,::-1] if tr else l).astype(int)
  def band(x):
   return next(((s,t-1) for s,t in p.rules.runs(M[:,x]) if s<=y<t),None)
  left=band(a-3);right=band(b+2)
  if not left or not right:continue
  s=max(left[0],right[0]);t=min(left[1],right[1])
  if t-s<6 or t-s>48 or min(left[1]-left[0],right[1]-right[0])>t-s+5:
   rejected.append([l,'no_matching_caps']);continue
  # require aligned exterior on at least one side and continuation behind each cap
  if min(abs(np.subtract(left,right)))>3 or min(M[s:t+1,a-9:a].mean(),M[s:t+1,b:b+9].mean())<.78:
   rejected.append([l,'weak_caps']);continue
  a=int(round(np.median([np.flatnonzero(row[:a+3])[-1] for row in M[s:t+1] if row[:a+3].any()])))
  b=int(round(np.median([b-3+np.flatnonzero(row[b-3:])[0] for row in M[s:t+1] if row[b-3:].any()])))
  q=np.array([[a,(s+t)/2],[b,(s+t)/2]])
  if tr:q=q[:,::-1]
  if any(norm(q-r,axis=1).max()<=3 for _,r in out):rejected.append([l,'duplicate']);continue
  rails=len(p.rules.runs((I[s:t+1,a+4:b-3]<205).mean(1)>.8))
  out.append(('window' if rails>=2 else 'gap',q))
 return out,rejected
