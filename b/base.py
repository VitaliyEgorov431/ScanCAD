from pathlib import Path
O=B=Path('.')
import os,sys,time,hashlib,json,platform
from pathlib import Path
import cv2 as cv,numpy as np,ezdxf,scipy,skimage
import audit,experiment,replay,solid,pipeline as p
from collections import Counter
from scipy.spatial import cKDTree
from numpy.linalg import norm
def js(x):return json.dumps(x,default=lambda a:a.tolist(),ensure_ascii=False,allow_nan=False)
def save(n,x):(O/n).write_text(js(x))
def sha(x):return hashlib.sha256(x).hexdigest()
def load(n):return json.loads(Path(n).read_text())
def stats(x):return [len(x),*np.percentile(x,[50,95,100])] if len(x) else [0,None,None,None]
def contacts(e):
 out=[[] for _ in e]
 if not len(e):return out
 tree=cKDTree(e.reshape(-1,2))
 for i,(a,b) in enumerate(e):
  v=b-a
  for j in tree.query_ball_point((a+b)/2,norm(v)/2+1e-5):
   k=j//2;q=e[k,j%2]
   if k==i or norm(q-a-v*np.clip((q-a)@v/max(v@v,1e-12),0,1))>1e-5:continue
   for u,w in [(i,k),(k,i)]:
    item=[w,q.tolist()]
    if item not in out[u]:out[u].append(item)
 return out
flip=np.array([1,-1])
