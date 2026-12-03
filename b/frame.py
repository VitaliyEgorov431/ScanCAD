from .refine import *
def rectangles(im):
 ink=(im<180).astype('uint8')
 _,lab,st,_=cv.connectedComponentsWithStats(ink)
 log=[]
 for i,(x,y,w,h,area) in enumerate(st[1:],1):
  if not (32<=h<=110 and 1.6<=w/h<=4 and area>=2*(w+h)):continue
  patch=ink[y:y+h,x:x+w]
  component=lab[y:y+h,x:x+w]==i
  sides=[];pens=[];cover=[]
  # measure from outside; a digit touching the inside can only increase run length
  for a in [component,component[::-1],component.T,component.T[::-1]]:
   a=a[:min(24,len(a)),9:-9]
   first=a.argmax(0);valid=a.any(0)&(first<=2)
   run=np.cumprod(a|(np.arange(len(a))[:,None]<first),axis=0).sum(0).astype(float)-first
   cover.append(np.mean(valid&(run>=3)))
   pen=np.percentile(run[valid],15) if valid.any() else 0
   pens.append(pen);sides.append(np.median(first[valid])+(pen-1)/2 if valid.any() else 0)
  r=dict(box=[x,y,x+w,y+h],pen=pens,cover=cover,reason='border');log.append(r)
  if min(cover)<.96 or min(pens)<4 or max(pens)>9 or np.ptp(pens)>2:continue
  t,b,l,u=sides
  r['axisbox']=[x+l,y+t,x+w-1-u,y+h-1-b]
  pad=int(np.ceil(max(pens)))+2
  core=patch[pad:-pad,pad:-pad]
  if min(core.shape)<12:continue
  # disjoint columns of tall glyphs in the interior
  glyphs=[]
  for s,d in p.rules.runs(core.any(axis=0)):
   ys=np.flatnonzero(core[:,s:d].any(1))
   if d-s>=4 and len(ys)>=.62*len(core):glyphs.append([s,d])
  r.update(glyphs=glyphs,density=core.mean(),reason='content')
  if not (2<=len(glyphs)<=8 and .14<=core.mean()<=.62):continue
  r['reason']='frame'
 return log
def select(im,e):
 log=rectangles(im);cs=contacts(e);removed=set()
 for r in log:
  if r['reason']!='frame':continue
  lo=np.array(r['axisbox'][:2]);hi=np.array(r['axisbox'][2:])
  margin=max(r['pen'])/2+2
  hit=set()
  for i,l in enumerate(e):
   if np.any(l<lo-margin) or np.any(l>hi+margin):continue
   dim=abs(l[1]-l[0]).argmin()
   if min(abs(l[:,dim]-b[dim]).max() for b in [lo,hi])<=margin:hit.add(i)
  r['indices']=sorted(hit)
  if any(j not in hit for i in hit for j,q in cs[i]):
   r['reason']='external_contact';continue
  removed.update(hit)
 src=[i for i in range(len(e)) if i not in removed]
 return src,sorted(removed),log
