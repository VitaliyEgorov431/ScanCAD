"""Rebuild one ScanCAD drawing with grouped source lines and a CAD wall material layer."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import ezdxf
from ezdxf import zoom
import numpy as np
from PIL import Image,ImageOps
from shapely.ops import unary_union

from geometry import clean, generate, polygons, poly_mask
from details import detail_layer,text_layers


def image_gray(path):
    with Image.open(path) as source:
        image=ImageOps.exif_transpose(source).convert("RGBA")
        return np.asarray(Image.alpha_composite(Image.new("RGBA",image.size,"white"),image).convert("L"))


def read_walls(path, height, layer="WALLS", origin="bottom"):
    doc=ezdxf.readfile(path)
    if doc.audit().has_errors:
        raise ValueError(f"Corrupt DXF: {path}")
    result=[]
    for ref in doc.modelspace().query(f'INSERT[layer=="{layer}"]'):
        parts,holes={},{}
        for i,entity in enumerate(ref.virtual_entities()):
            if entity.dxftype()=="HATCH":
                continue
            if entity.dxftype()!="LWPOLYLINE" or not entity.closed or entity.has_arc:
                raise ValueError(f"Unsupported material in {path}")
            points=np.asarray(entity.get_points("xy"))
            points[:,1]=(height if origin=="bottom" else 0)-points[:,1]
            key=entity.get_xdata("WALLPART")[0].value if entity.has_xdata("WALLPART") else i
            target=holes if entity.dxf.layer=="VOID" else parts
            target.setdefault(key,[]).append(clean(points))
        if not parts or holes.keys()-parts.keys():
            raise ValueError(f"Unpaired ring in {path}")
        result.append(unary_union([unary_union(v).difference(unary_union(holes.get(k,[]))) for k,v in parts.items()]))
    return result


def trace_points(e):
    if e.dxftype()=="ARC":
        pts=e.flattening(.15)
    elif e.dxftype()=="LINE":
        pts=[e.dxf.start,e.dxf.end]
    else:
        raise ValueError(f"ScanCAD stroke entities must be LINE or ARC. Got {e.dxftype()}")
    return np.array([(p.x,-p.y) for p in pts])


def signature(e):
    if e.dxftype()=="LINE":
        return "line",tuple(e.dxf.start),tuple(e.dxf.end)
    if e.dxftype()=="ARC":
        return "arc",tuple(e.dxf.center),e.dxf.radius,e.dxf.start_angle,e.dxf.end_angle
    raise ValueError(f"Unsupported drawing primitive: {e.dxftype()}")


def assignments(lines, shapes, size):
    """Assign a stroke at most once; calibrate to native scan resolution."""
    tol=max(2.5,min(5.,max(size)*.0019))
    owner=np.full(len(lines),-1)
    best=np.zeros(len(lines))
    starts=np.zeros((len(lines),2))
    samples=[]
    for idx,entity in enumerate(lines):
        coords=trace_points(entity)
        start,end=coords[0],coords[-1]
        starts[idx]=(start+end)/2
        length=np.linalg.norm(end-start)
        if entity.dxftype()!="LINE" or length<8:
            samples.append(None)
            continue
        points=np.rint(np.linspace(start,end,max(6,int(length/2)+1))).astype(int)
        samples.append((points,(end-start)/length))
    for idx,shape in enumerate(shapes):
        x,y,X,Y=shape.bounds
        margin=round(tol)+7
        left,top=int(x)-margin,int(y)-margin
        right,bottom=int(X)+margin+1,int(Y)+margin+1
        candidates=np.flatnonzero((starts[:,0]>=x-tol)&(starts[:,0]<=X+tol)&
                                  (starts[:,1]>=y-tol)&(starts[:,1]<=Y+tol))
        if candidates.size==0:
            continue
        m=poly_mask([shape],(right-left,bottom-top),(left,top))
        edge=m-cv2.erode(m,np.ones((3,3),np.uint8))
        distance=cv2.distanceTransform(1-edge,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        blur=cv2.GaussianBlur(m.astype(np.float32),(0,0),max(1.2,tol*.55))
        gx=cv2.Sobel(blur,cv2.CV_32F,1,0)
        gy=cv2.Sobel(blur,cv2.CV_32F,0,1)
        for i in candidates:
            if samples[i] is None:continue
            p,u=samples[i]
            local=p-[left,top];xx=local[:,0].clip(0,right-left-1);yy=local[:,1].clip(0,bottom-top-1)
            dx,dy=gx[yy,xx],gy[yy,xx]
            norm=np.hypot(dx,dy)
            dist=distance[yy,xx]
            consensus=((dist<=tol)&(norm>.01)&(abs(dx*u[0]+dy*u[1])<=.5*norm)).mean()
            score=consensus-.02*np.minimum(5,dist).mean()
            if consensus>=.75 and score>best[i]:
                best[i]=score
                owner[i]=idx
    return owner


def add_wall_block(doc,idx,shape,parent,filled,contour_layer="0"):
    block=doc.blocks.new(f"WALL_UNIT_{idx:04}")
    # Use a base point at the wall centroid for useful CAD grips.
    anchor=(round(shape.centroid.x),-round(shape.centroid.y))
    for j,part in enumerate(polygons(shape)):
        if filled:
            hatch=block.add_hatch(color=7,dxfattribs={"layer":"WALL_FILL"})
        for role,ring in [("0",part.exterior),*(("VOID",v) for v in part.interiors)]:
            pts=[(x-anchor[0],-y-anchor[1]) for x,y in list(ring.coords)[:-1]]
            obj=block.add_lwpolyline(pts,close=True,dxfattribs={"layer":role if role=="VOID" else contour_layer})
            obj.set_xdata("WALLPART",[(1071,j)])
            if filled:
                hatch.paths.add_polyline_path(pts,is_closed=True,flags=1 if role=="0" else 0)
    ref=doc.modelspace().add_blockref(block.name,anchor,dxfattribs={"layer":"WALL_MATERIAL"})
    ref.set_xdata("SCANCAD_PLUS",[(1000,parent),(1071,idx)])
    return ref


def make_complete(path,gray,trace_dxf,mask_dxf=None,cubi_dxf=None,labels=None,strategy="auto",post_fit=None):
    size=(gray.shape[1],gray.shape[0])
    mask=read_walls(mask_dxf,size[1]) if mask_dxf else []
    cubi=read_walls(cubi_dxf,size[1]) if cubi_dxf else []
    if strategy=="auto":
        strategy="cut" if mask or cubi else "full"
    if strategy=="local":
        from local_material import local_result
        shapes,parents,info=local_result(gray,mask,cubi)
    elif strategy=="energy":
        from face_energy import refine
        shapes,parents,info=generate(gray,mask,cubi,"cut" if mask or cubi else "full")
        if not (info["filled"] and info["fit_ink_iou"]>info["base_ink_iou"]+.01):
            shapes,changes=refine(gray,shapes)
            info.update(changes)
    else:
        shapes,parents,info=generate(gray,mask,cubi,strategy)
    if post_fit is not None:
        shapes,info["corrected_sides"]=post_fit(gray,shapes)
    doc=ezdxf.readfile(trace_dxf)
    if doc.audit().has_errors:raise ValueError("Invalid input DXF")
    ms=doc.modelspace()
    lines=list(ms.query('*[layer=="DRAWING"]'))
    if not lines:raise ValueError("A ScanCAD --mode stroke drawing is required")
    original=Counter(signature(e) for e in lines)
    trace_image=np.zeros_like(gray)
    for entity in lines:
        cv2.polylines(trace_image,[np.rint(trace_points(entity)).astype(np.int32)],False,1,1)
    owner=assignments(lines,shapes,size)
    filled=bool(info["filled"] and info["fit_ink_iou"]>info["base_ink_iou"]+.01)
    doc.layers.new("WALL_TRACES",dxfattribs={"color":7})
    for layer in ("WALL_MATERIAL","VOID","WALL_FILL"):
        doc.layers.new(layer,dxfattribs={"color":7})
    if not filled:doc.layers.get("WALL_MATERIAL").off()
    fills=info.pop("render_fill",[filled]*len(shapes))
    if filled and not all(fills):
        doc.layers.new("WALL_CONTOURS",dxfattribs={"color":7}).off()
    for app in ("SCANCAD_PLUS","WALLPART"):
        if not doc.appids.has_entry(app):doc.appids.new(app)
    info.update(detail_layer(doc,gray,trace_image,labels or []))
    high,low=text_layers(doc,labels or [])
    info.update(ocr_consistent=high,ocr_review=low)
    for i,(shape,parent) in enumerate(zip(shapes,parents,strict=True)):
        name="WALL_CONTOURS" if filled and not fills[i] else "0"
        wall=add_wall_block(doc,i+1,shape,parent,fills[i],name)
        ids=np.flatnonzero(owner==i)
        if ids.size:
            block=doc.blocks.new(f"TRACE_UNIT_{i+1:04}")
            for idx in ids:
                e=lines[idx]
                ms.move_to_layout(e,block)
                e.dxf.layer="0"
            trace=ms.add_blockref(block.name,(0,0),dxfattribs={"layer":"WALL_TRACES"})
            trace.set_xdata("SCANCAD_PLUS",[(1000,parent),(1005,wall.dxf.handle)])
    zoom.extents(ms)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial.dxf")
    doc.saveas(tmp)
    after=ezdxf.readfile(tmp)
    if after.audit().has_errors:raise ValueError("DXF audit failed")
    preserved=list(after.modelspace().query('*[layer=="DRAWING"]'))
    refs=list(after.modelspace().query('INSERT[layer=="WALL_TRACES"]'))
    moved=[e for ref in refs for e in ref.virtual_entities()]
    if Counter(signature(e) for e in preserved+moved)!=original:
        raise RuntimeError("Source strokes changed after grouping")
    recovered=read_walls(tmp,size[1],"WALL_MATERIAL","top")
    for before,checked in zip(shapes,recovered,strict=True):
        if before.symmetric_difference(checked).area>1e-5:
            raise RuntimeError("DXF changed occupied material")
    info.update(source_entities=len(lines),assigned_entities=len(moved),groups=len(refs),
                material_instances=len(shapes),retained_original_geometry=True,
                visible_wall_material=filled)
    tmp.replace(path)
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--trace",type=Path,help="Existing ScanCAD stroke DXF")
    parser.add_argument("--scancad",type=Path,help="Path to ScanCAD scan.py when --trace is omitted")
    parser.add_argument("--mask",type=Path,help="Mask R-CNN instance DXF in scan pixels (x, H-y)")
    parser.add_argument("--cubi",type=Path,help="CubiCasa instance DXF with openings in the same frame")
    parser.add_argument("--labels",type=Path,help="Optional precomputed OCR words JSON")
    parser.add_argument("--windows-ocr",action="store_true",help="Run the included local Windows OCR adapter")
    parser.add_argument("--strategy",default="auto",choices=("auto","original","cut","fit","full","local","energy"),
                        help="Contour processing: auto uses conservative neck cuts with ML or geometric pairs without ML")
    args=parser.parse_args()
    if args.out.exists():parser.error("Choose a new file for the output")
    if not args.trace and not args.scancad:
        args.scancad=Path(__file__).resolve().parents[2]/"scan.py"
        if not args.scancad.exists():parser.error("Provide --trace or --scancad path/to/scan.py")
    cv2.setNumThreads(2);cv2.setRNGSeed(0)
    with tempfile.TemporaryDirectory() as work:
        if not args.trace:
            folder=Path(work)/"trace"
            # Use an ASCII filename for the legacy subprocess. The input is decoded
            # once and normalized to the exact pixel grid used by this converter.
            image_path=Path(work)/"scan.png"
            Image.fromarray(image_gray(args.scan)).save(image_path)
            subprocess.run([sys.executable,args.scancad,image_path,folder,"--mode","stroke"],check=True)
            args.trace=folder/"plan.dxf"
        gray=image_gray(args.scan)
        labels=json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else []
        if args.windows_ocr:
            from ocr_words import read_words
            labels=read_words(Image.fromarray(gray), Path(__file__).with_name("ocr.ps1"))
        result=make_complete(args.out,gray,args.trace,args.mask,args.cubi,labels,args.strategy)
        print(json.dumps(result,indent=2))

if __name__=="__main__":main()
