import numpy as np,cv2
from numpy.linalg import norm
def cross(u,v):return u[...,0]*v[...,1]-u[...,1]*v[...,0]
def tls(p):
 v=cv2.fitLine(p.astype('float32'),cv2.DIST_HUBER,0,.001,.001).flatten().astype(float)
 u=v[:2]/norm(v[:2]);c=v[2:]
 return c+(p[[0,-1]]-c)@u[:,None]*u,abs(cross(p-c,u))
def circle(p):
 q=p-p.mean(0)
 a=np.column_stack([2*q,np.ones(len(p))])
 z=np.linalg.lstsq(a,(q*q).sum(1),rcond=None)[0]
 c=z[:2]+p.mean(0)
 return c,np.mean(norm(p-c,axis=1))
def fit_chain(p,pin=True):
 """Scan xy down. ARC = center, radius, DXF start and positive sweep in radians."""
 p=np.asarray(p,float)
 if len(p)<2 or not np.isfinite(p).all():raise ValueError('invalid chain')
 g,d=tls(p)
 def model(k,g,d,penalty):
  return dict(type=k,geometry=g,error=float(d.max()),rms=float(np.sqrt(np.mean(d*d))),score=float(np.mean(d*d)+penalty))
 if pin:
  g=p[[0,-1]];v=g[1]-g[0];d=abs(cross(p-g[0],v))/max(norm(v),1e-9) if norm(v) else norm(p-g[0],axis=1)
 alt=[model('LINE',g,d,0)]
 if len(p)>=5:
  best=None
  for i in np.unique(np.r_[np.linspace(1,len(p)-2,min(15,len(p)-2)).astype(int),np.clip(d.argmax(),1,len(p)-2)]):
   e=[]
   for t in [p[:i+1],p[i:]]:
    v=t[-1]-t[0];h=t-t[0];e.extend(norm(h-np.clip(h@v/max(v@v,1e-9),0,1)[:,None]*v,axis=1))
   m=model('TWO_LINES',p[[0,i,-1]],np.array(e),.65)
   if best is None or m['score']<best['score']:best=m
  alt.append(best)
 if len(p)>=24 and norm(p[-1]-p[0])>=18:
  c,r=circle(p)
  if pin:
   mid=(p[0]+p[-1])/2;v=(p[-1]-mid);u=np.array([-v[1],v[0]])/norm(v)
   q=p-mid;t=2*q@u
   c=mid+u*(t@((q*q).sum(1)-v@v)/max(t@t,1e-9));r=norm(p[0]-c)
  q=p-c;a=np.unwrap(np.arctan2(-q[:,1],q[:,0]));s=abs(a[-1]-a[0])
  drift=max(norm(circle(t)[0]-c) for t in [p[len(p)//10:],p[:-max(1,len(p)//10)]])
  m=model('ARC',[c,r,min(a[0],a[-1]),s],abs(norm(q,axis=1)-r),.35)
  m.update(center_drift=drift,valid=bool(.55<s<5.9 and r>=12 and drift<=max(3,.12*r) and r*(abs(np.diff(a)).sum()-s)<6 and m['error']<=2.4 and m['rms']<1.1))
  alt.append(m)
 return dict(min((x for x in alt if x.get('valid',True)),key=lambda x:x['score']),alternatives=alt)
