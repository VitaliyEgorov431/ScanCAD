"""Learn to place all four sides of a wall from the local grayscale raster."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,json,random,sys,zipfile
import cv2,numpy as np
import torch,torch.nn as nn,torch.nn.functional as F
from scipy.ndimage import find_objects
from localnet import block
torch.set_num_threads(2);cv2.setNumThreads(1)
X,Y=160,80
def patch(gray,box):
    x,y,r,b=box
    transposed=r-x<b-y
    if transposed:gray=gray.T;x,y,r,b=y,x,b,r
    # Normalize long and short axes separately. The proposal always appears in
    # the central half of the patch. No image use outside this local region.
    W,H=max(r-x,2.),max(b-y,2.);cx=(r+x)*.5;cy=(b+y)*.5
    dx=W*2/X;dy=H*3/Y
    u=cx-X*dx/2;v=cy-Y*dy/2
    mat=np.array([[dx,0,u+.5*dx],[0,dy,v+.5*dy]],float)
    if transposed:mat=mat[::-1];gray=gray.T
    field=cv2.warpAffine(gray,mat,(X,Y),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=255)
    return field,np.array([u,v,dx,dy,float(transposed)])
def world(coords,base):
    u,v,dx,dy,transpose=base.T
    p=np.stack([u+coords[:,0]*dx,v+coords[:,1]*dy,u+coords[:,2]*dx,v+coords[:,3]*dy],1)
    return np.where(transpose[:,None]>0,p[:,[1,0,3,2]],p)
class Fit(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.ModuleList([block(a,b) for a,b in [(3,16),(16,32),(32,64),(64,96)]])
        self.decoder=nn.ModuleList([block(a+b,b) for a,b in [(96,64),(64,32),(32,16)]])
        self.head=nn.Conv2d(16,4,1)
        y,x=torch.meshgrid(torch.linspace(-1,1,Y),torch.linspace(-1,1,X),indexing="ij")
        self.register_buffer("pos",torch.stack([x,y],0)[None])
    def forward(self,p):
        p=1-p[:,None].float()/255.
        h=torch.cat([p,self.pos.expand(len(p),2,Y,X)],1);saved=[]
        for i,block0 in enumerate(self.encoder):
            h=block0(F.max_pool2d(h,2) if i else h);saved.append(h)
        for block0,skip in zip(self.decoder,reversed(saved[:-1])):
            h=block0(torch.cat([F.interpolate(h,scale_factor=2),skip],1))
        raw=self.head(h).float()
        return raw[:,[0,2]].mean(2),raw[:,[1,3]].mean(3)

def centers(raw):
    outputs=[];confs=[]
    for z in raw:
        idx=z.argmax(-1)
        positions=torch.arange(z.size(2),device=z.device)+.5
        weights=z.softmax(-1)*((positions-idx[...,None]-.5).abs()<4)
        conf=weights.sum(-1);confs.append(conf)
        outputs.append((weights*positions).sum(-1)/conf.clamp(min=.000001))
    return torch.stack(outputs,dim=-1).flatten(1),torch.stack(confs,dim=-1).flatten(1)
def paired(p,q):
    a,b,c,d=p.T;x,y,r,t=q.T
    both=np.maximum(0,np.minimum(c,r)-np.maximum(a,x))*np.maximum(0,np.minimum(d,t)-np.maximum(b,y))
    return both/np.maximum((d-b)*(c-a)+(t-y)*(r-x)-both,.001)
