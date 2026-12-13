"""Inference for an optional local, count-preserving wall adjustment."""
from pathlib import Path
import hashlib
import numpy as np
from shapely.geometry import box
from local_fit import torch,Fit,centers,patch,world,paired

def load_weights(path,device):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!="9c28b71a386950dc23e58f528c78e3be3af5276029fa456a1367779433de1c26":
            raise ValueError("Invalid localizer checkpoint")
    obj=Fit().to(device)
    obj.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return obj.eval()

@torch.no_grad()
def refine_local(gray,shapes,model,confidence=.40):
    ids=[];images=[];meta=[];rect=[]
    for i,poly in enumerate(shapes):
        x,y,X,Y=poly.bounds
        w,h=X-x,Y-y
        if min(w,h)<3 or max(w,h)<12 or poly.area<.70*w*h:continue
        field,frame=patch(gray,(x,y,X,Y))
        ids.append(i);images.append(field);meta.append(frame);rect.append((x,y,X,Y))
    if not ids:return shapes,0
    measures=[];scores=[]
    for i in range(0,len(ids),72):
        inp=torch.as_tensor(np.array(images[i:i+72]),device=next(model.parameters()).device)
        out,conf=centers(model(inp))
        measures.extend(out.cpu().numpy());scores.extend(conf.cpu().numpy())
    est=world(np.array(measures),np.array(meta))
    valid=(paired(np.array(rect),est)>.49)&(np.array(scores).min(1)>=confidence)
    corrected=list(shapes);changes=0
    for j in np.flatnonzero(valid):
        new=box(*est[j])
        if new.area<=0:continue
        i=ids[j]
        if new.intersection(shapes[i]).area<.62*max(new.area,shapes[i].area):continue
        corrected[i]=new;changes+=1
    return corrected,changes
