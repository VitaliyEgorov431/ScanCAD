from .connect import *
def profile(im,l):
 u=(l[1]-l[0])/norm(l[1]-l[0]);n=np.array([-u[1],u[0]])
 t=np.linspace(0,norm(l[1]-l[0]),round(norm(l[1]-l[0]))+1)
 off=np.arange(-24,25);q=l[0]+t[:,None]*u
 ink=sample(im,q[:,None]+off[None,:,None]*n)<180
 # connected central stroke, ignoring separate hatch lines
 a=np.cumprod(ink[:,24::-1],1).sum(1).astype(float)
 b=np.cumprod(ink[:,24:],1).sum(1).astype(float)
 width=np.maximum(0,a+b-1)
 pad=min(8,len(t)//4)
 w=width[pad:-pad] if pad else width
 flank=ink[pad:-pad] if pad else ink
 return dict(length=t[-1],width=width,median=np.median(w),strong=(w>=8).mean(),offset=(b-a)/2,flanks=[flank[:,0:17].mean(),flank[:,-17:].mean()])
