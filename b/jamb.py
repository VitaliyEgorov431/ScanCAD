from .connect import *
from .method import filled
def inner(im,m,l):
 u=(l[1]-l[0])/norm(l[1]-l[0]);n=np.array([-u[1],u[0]])
 off=np.arange(-35,36);normal=n*off[:,None]
 band=sample(m,l[0]-3*u+normal)*sample(m,l[1]+3*u+normal)
 band=next(((a,b) for a,b in p.rules.runs(band) if a<=35<b),None)
 if band is None:return l,dict(status='no_band')
 a,b=band;trim=max(1,int(.16*(b-a)));nq=normal[a+trim:b-trim]
 if len(nq)<3:return l,dict(status='thin_band')
 ends=[];profiles=[]
 for q,v in [(l[0],u),(l[1],-u)]:
  t=np.arange(10)
  ink=sample(im,q+nq[:,None]+t[:,None]*v)
  prof=(ink<190).mean(0);profiles.append(prof)
  # a distinct dark line beyond a bright separator
  runs=[(s,h) for s,h in p.rules.runs(prof>=.70) if 1<=s<=7 and h-s<=3 and min(prof[:s])<.4 and h<9 and prof[h]<.5]
  ends.append((sum(runs[0])-1)/2 if runs else None)
 ok=all(x is not None for x in ends)
 return (l+np.array([ends[0],-ends[1]])[:,None]*u if ok else l),dict(status='both' if ok else 'ambiguous',offsets=ends,profiles=profiles)
