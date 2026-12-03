import numpy as np,cv2,json,time
from scipy.optimize import least_squares
from numpy.linalg import norm
from .run import gray as im
ink=np.clip((248-im.astype(float))/115,0,1).astype('float32')
def sample(q,src=ink):
 x,y=np.moveaxis(np.round(q).astype(int),-1,0)
 return src[y.clip(0,len(im)-1),x.clip(0,im.shape[1]-1)]
def candidates():
 small=cv2.resize(ink,None,fx=1/3,fy=1/3,interpolation=cv2.INTER_AREA)
 cand=[]
 for dx,dy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
  a=small[::dy,::dx].copy();best=np.zeros_like(a);rad=best.copy()
  for R in range(12,51):
   y,x=np.indices((R+5,R+5));d=np.hypot(x,y)-R
   kernel=(np.exp(-d*d/.9)-.36*np.exp(-(abs(d)-2.3)**2/1.3))*(np.minimum(x,y)>R*.09)
   kernel/=kernel.clip(0).sum()
   v=cv2.filter2D(a,-1,kernel,anchor=(0,0),borderType=cv2.BORDER_CONSTANT)
   sel=v>best;best[sel]=v[sel];rad[sel]=R
  for y,x in zip(*np.where((best>.18)&(best==cv2.dilate(best,np.ones((5,5),np.uint8))))):
   c=np.array([x if dx==1 else a.shape[1]-x-1,y if dy==1 else len(a)-y-1])*3+1
   cand.append((float(best[y,x]),c.astype(float),float(rad[y,x]*3),np.array([dx,dy])))
 return sorted(cand,key=lambda z:-z[0])
def fit(c,R,d):
 u=np.linspace(.09,1.48,121);U=np.c_[np.cos(u),np.sin(u)]*d
 for w in [5,3,3]:
  z=np.arange(-w,w+.1,.5)
  q=c+(R+z[None,:,None])*U[:,None,:]
  v=sample(q);good=(v.max(1)>.16)&(v.mean(1)<.8)
  if sum(good)<60:return
  off=(v@z)/np.maximum(v.sum(1),.01)
  P=(c+(R+off[:,None])*U)[good]
  res=least_squares(lambda a:norm(P-a[:2],axis=1)-a[2],np.r_[c,R],loss='soft_l1',f_scale=.6)
  c,R=res.x[:2],res.x[2]
  if not 30<R<170:return
 return c,R,np.mean(good),float(np.median(abs(res.fun)))
def radial(c,R,u,v):
 z=np.arange(-.2*R,.2*R+.01,.5)
 pos=np.linspace(.09,.90,70)*R
 q=c+z[:,None,None]*v+pos[None,:,None]*u
 V=sample(q);support=(V>.12).mean(1)
 score=V.mean(1)+support*.4-.4*(sample(q+5*v)+sample(q-5*v)).mean(1)-abs(z)*.008
 i=score.argmax()
 # subpixel center of stroke
 sel=abs(z-z[i])<=2
 b=np.average(z[sel],weights=V[sel].mean(1)+1e-5)
 return b,support[i],score[i]
def detect():
 result=[]
 for strength,c,R,d in candidates():
  fitdata=fit(c,R,d)
  if fitdata is None:continue
  c,R,s,err=fitdata
  U=np.diag(d);L=[radial(c,R,u,v) for u,v in [U,U[::-1]]]
  if s<.67 or err>1.1 or max(row[1] for row in L)<.55:continue
  if any(norm(c+R*d*.707-e['c']-e['R']*e['d']*.707)<25 for e in result):continue
  result.append(dict(c=c,R=R,d=d,L=L,strength=strength,s=s,err=err))
 return result

