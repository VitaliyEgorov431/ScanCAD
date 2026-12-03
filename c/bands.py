from .base import *
params=dict(ink=205,aspect=1.25,edge=.60,fill=.85,simultaneous=.50)
def inspect(P,im):
 from .method import geometry,read
 D=P['elements'];A=np.array([r['geometry'] for r in D]);U,L=geometry(A)
 ink=im<params['ink']
 def pixels(pts):
  valid=((pts>=0)&(pts<=np.array(im.shape[::-1])-1)).all(-1)
  return read(ink,pts.reshape(-1,2)).reshape(valid.shape),valid
 pairs=sorted({tuple(sorted((i,j))) for i,r in enumerate(D) for j,*_ in r['pairs']})
 records=[];accepted={k:set() for k in ['geometry','edges','band','noaspect']}
 for i,j in pairs:
  u=U[i];a=A[i,0];z=(A[j]-a)@u;lo=max(0,z.min());hi=min(L[i],z.max())
  if hi<=lo:continue
  t=np.linspace(lo+.05*(hi-lo),hi-.05*(hi-lo),max(3,int(hi-lo)+1))[:,None]
  x=a+t*u;y=A[j,0]+(t-z[0])/(z[1]-z[0])*(A[j,1]-A[j,0])
  width=norm(y-x);v=(y-x)/width[:,None]
  # Each cross-section needs dark ink inside and observable light outside each face.
  def face(p,n):
   dark,valid=pixels(p[:,None]+n[:,None]*np.array([1,2])[:,None])
   outer,obs=pixels(p[:,None]-n[:,None]*np.array([2,3,4])[:,None])
   return (dark&valid).any(1)&((~outer)&obs).any(1)
  left=face(x,v);right=face(y,-v)
  h=np.linspace(.10,.90,max(3,int(np.ceil(width.max()))))[:,None]
  dark,valid=pixels(x[:,None]+(y-x)[:,None]*h)
  fill=(dark&valid).mean(1);both=(left&right&(fill>=params['fill'])).mean()
  aspect=(hi-lo)/np.median(width)
  geom=aspect>=params['aspect']
  edge=min(left.mean(),right.mean())>=params['edge'] and (left&right).mean()>=params['simultaneous']
  solid=fill.mean()>=params['fill'] and both>=params['simultaneous']
  flags=dict(geometry=geom,edges=geom and edge,band=geom and edge and solid,noaspect=edge and solid)
  for k,ok in flags.items():
   if ok:accepted[k].update([i,j])
  records.append(dict(ids=[i,j],span=[lo,hi],width=[width.min(),np.median(width),width.max()],aspect=aspect,left=left.mean(),right=right.mean(),fill=fill.mean(),both=both,flags=flags))
 return records,accepted

