from .connect import *
def short(im):
 out=[]
 for tr in [False,True]:
  m=((im.T if tr else im)<180).astype('uint8')
  m=cv.morphologyEx(m,cv.MORPH_OPEN,np.ones((1,15),np.uint8))
  _,lab,st,_=cv.connectedComponentsWithStats(m)
  for i,(x,y,w,h,area) in enumerate(st[1:],1):
   if h>w*.18+12 or area/w<5 or w>86:continue
   yy,xx=np.where(lab[y:y+h,x:x+w]==i)
   count=np.bincount(xx);mid=np.bincount(xx,weights=yy)/count
   t=np.arange(w);ok=abs(count-np.median(count))<=2
   if ok.sum()<8:continue
   fit=np.polyfit(t[ok],mid[ok],1)
   if np.median(abs(mid-np.polyval(fit,t)))>2:continue
   q=np.array([[x,y+fit[1]],[x+w-1,y+np.polyval(fit,w-1)]])
   out.append(q[:,::-1] if tr else q)
 return np.array(out).reshape(-1,2,2)

def same(l,e):
 u,L=dirs(e);v=l[1]-l[0];t=((l[:,None]-e[:,0])*u).sum(2)
 delta=norm(l[:,None]-e[:,0]-t[:,:,None]*u,axis=2)
 return (abs(u@v)>.97*norm(v))&(delta.min(0)<6)&(np.minimum(t.max(0),L)-np.maximum(0,t.min(0))>4)
def extend(im,e,rev):
 C=np.concatenate([short(im).reshape(-1,2,2),rev[dirs(rev)[1]<=86]])
 selected=[];log=[];original=len(e)
 for step in range(2):
  anchors=e.copy();U,L=dirs(anchors)
  for l in C:
   if same(l,e).any():continue
   v=l[1]-l[0];u=v/norm(v);n=np.array([-u[1],u[0]])
   q=l[0]+np.linspace(.18,.82,19)[:,None]*v
   ink=sample(im,q[:,None]+np.arange(-3,4)[None,:,None]*n)<180
   if ink.mean()<.82:continue
   d=norm(l[:,None,None]-anchors,axis=-1).min(axis=(0,2))
   ids=np.flatnonzero((abs(U@u)<.15)&(d<12)&((L>=100)|(np.arange(len(L))>=original)))
   if not len(ids):continue
   j=int(ids[d[ids].argmin()])
   a,b=np.unravel_index(norm(l[:,None]-anchors[j],axis=2).argmin(),(2,2))
   if (sample(im,np.linspace(l[a],anchors[j,b],16))<180).mean()<.8:continue
   selected.append(l);log.append(dict(step=step,anchor=j,line=l,ink=ink.mean()))
   e=np.concatenate([e,[l]])
 save('short_log.json',log)
 return e,np.array([l for l in rev if not same(l,np.array(selected)).any()]) if selected else rev
