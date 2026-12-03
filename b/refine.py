from .probe import *
def refine(im,e,n,pen,trim):
 cs=contacts(e);kept=[];source=[];rev=[];log=[]
 for i,line in enumerate(e):
  l=line.copy()
  if i>=n:
   r=profile(im,l);v=dict(source=i,line=line,profile=r,action='keep',tests=[])
   log.append(v)
   if pen and r['median']<8:
    rev.append(l);v['action']='review';continue
   if trim:
    for j,xy in cs[i]:
     q=np.array(xy)
     if min(norm(l-q,axis=1))<16 or (l[0]-q)@(l[1]-q)>=0:continue
     u=(l[1]-l[0])/norm(l[1]-l[0])
     a=[profile(im,np.array([q,x])) for x in l]
     weak=int(np.argmin([w['strong'] for w in a]))
     protected=any(norm(np.array(pos)-q)>1e-4 and (np.array(pos)-q)@(l[weak]-q)>0 for _,pos in cs[i])
     ok=not protected and a[weak]['strong']<=.2 and a[1-weak]['strong']>=.8
     v['tests'].append(dict(q=q,neighbor=j,arms=a,weak=weak,protected=protected,accepted=ok))
     if ok:
      rev.append(np.array([l[weak],q]));l[weak]=q;v['action']='trim'
   v['after']=l
  kept.append(l);source.append(i)
 return np.array(kept),source,rev,log
