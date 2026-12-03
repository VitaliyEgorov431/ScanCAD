from .method import *
def classify(im,ops):
 d=cv.distanceTransform((im>=220).astype('uint8'),cv.DIST_L2,5)
 out=[];log=[]
 for typ,l in ops:
  if typ=='gap':
   W=norm(l[1]-l[0]);best=0;fit=None
   t=np.deg2rad(np.arange(12,79,2))
   for a,b in [l,l[::-1]]:
    u=(b-a)/W
    for sign in [-1,1]:
     v=np.array([-u[1],u[0]])*sign
     dirs=np.cos(t[:,None])*u+np.sin(t[:,None])*v
     for h in range(-12,13,3):
      for s in [0,3,6]:
       c=a+h*v+s*u
       leaf=sample(d,c+np.linspace(.22,.85,22)[:,None]*W*v)
       if (leaf<=2).mean()<.68:continue
       radii=W-np.arange(0,min(16,.24*W),2)
       q=c+radii[:,None,None]*dirs
       support=(sample(d,q)<=1.5).mean(1)
       clutter=((sample(d,q+4*dirs)<=1.5).mean(1)+(sample(d,q-4*dirs)<=1.5).mean(1))/2
       value=support-.45*clutter;j=value.argmax()
       if value[j]>best:best=value[j];fit=[c,radii[j],u,v]
   if best>=.65:typ='door'
   log.append(dict(interval=l,score=best,fit=fit,kind=typ))
  out.append((typ,l))
 return out,log
