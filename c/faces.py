from .method import *
config=dict(ray=80,break_run=6,contrast=.65,long=64,band_length=36,extended=48,extension=12,bridge_count=6,bridge_length=96)
def feature(P,im,bands):
 A=np.array([r['geometry'] for r in P['elements']]);U,L=geometry(A)
 band=np.zeros(len(A))
 for b in bands:
  if b['flags']['band']:
   for i in b['ids']:band[i]=max(band[i],b['span'][1]-b['span'][0])
 ink=im<205
 def edge(points,v):
  probes=points[:,None]+np.array([-4,-3,-2,0,1,2])[None,:,None]*v
  valid=((probes>=0)&(probes<=np.array(im.shape[::-1])-1)).all(-1)
  dark=read(ink,probes.reshape(-1,2)).reshape(valid.shape)
  return ((~dark)&valid)[:,:3].any(1)&(dark&valid)[:,3:].any(1)
 def run(a):
  bad=np.flatnonzero(np.convolve(~a,np.ones(config['break_run']),mode='valid')==config['break_run'])
  a=a[:bad[0]] if len(bad) else a
  t=np.cumsum(a);ok=t>=.75*np.arange(1,len(a)+1)
  return int(t[ok].max(initial=0))
 rows=[]
 for i,l in enumerate(A):
  u=U[i];ray=np.arange(1,config['ray']+1)[:,None]*u
  pts=sample(l);sides=[]
  for side in [-1,1]:
   v=side*np.array([-u[1],u[0]])
   contrast=edge(pts,v).mean();ext=[run(edge(l[0]-ray,v)),run(edge(l[1]+ray,v))]
   sides.append((contrast,sum(ext),side,ext))
  contrast,total,side,ext=max(sides)
  local=(contrast>=config['contrast'] and L[i]>=config['long']) or band[i]>=config['band_length']
  continued=contrast>=config['contrast'] and total>=config['extension'] and L[i]+total>=config['extended']
  rows.append(dict(id=i,length=L[i],side=side,contrast=contrast,extension=ext,band_span=band[i],local=bool(local),continued=bool(continued)))
 return rows
def select(P,markers,mode):
 A=np.array([r['geometry'] for r in P['elements']]);U,L=geometry(A)
 rows=P['faces'];seeds={}
 for i,r in enumerate(rows):
  if r['local']:seeds[i]='local'
  elif mode!='noray' and r['continued']:seeds[i]='ray'
  elif (r['band_span']>0 or r['contrast']>=.65) and opnear(A[i],markers):seeds[i]='jamb'
 # Bounded walks between two distinct seeds, not recursive growth.
 links=collections.defaultdict(list)
 for i,l in enumerate(A):
  for n,x in enumerate(l):links[tuple(x)].append((i,n))
 bridges={}
 def walk(start,last,p,path,length):
  for i,n in links[tuple(p)]:
   if i==last or i==start or i in path:continue
   cosine=abs(U[i]@U[last])
   if .32<cosine<.96:continue
   if i in seeds:
    for j in path:bridges.setdefault(j,[start,*path,i])
   elif len(path)<config['bridge_count'] and length+L[i]<=config['bridge_length'] and P['elements'][i]['support']>=.75:
    walk(start,i,A[i,1-n],path+[i],length+L[i])
 if mode!='nobridge':
  for i in sorted(seeds):
   for p in A[i]:walk(i,i,p,[],0)
 return set(seeds)|set(bridges),dict(seeds=seeds,bridges=bridges)

