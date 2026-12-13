"""Local scan-to-DXF runner. Images and model outputs stay on this computer."""
import argparse, contextlib, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
from functools import partial
from types import SimpleNamespace
import cv2, ezdxf, numpy as np
from PIL import Image,ImageOps
from shapely import union_all
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"code"))
from get_weights import WEIGHTS
import convert
from geometry import clean,polygons
from mask_predict import geometry

def export(groups,path,h):
    doc=ezdxf.new("R2010");doc.units=0;doc.appids.new("WALLPART")
    for layer in ("WALLS","VOID"):doc.layers.new(layer)
    for i,shape in enumerate(groups):
        pieces=polygons(shape)
        if not pieces:continue
        block=doc.blocks.new(f"WALL_{i+1:04d}")
        for j,g in enumerate(pieces):
            for role,ring in [("WALLS",g.exterior),*(("VOID",q) for q in g.interiors)]:
                e=block.add_lwpolyline([(a,h-v) for a,v in list(ring.coords)[:-1]],close=True,dxfattribs={"layer":role})
                e.set_xdata("WALLPART",[(1071,j)])
        doc.modelspace().add_blockref(block.name,(0,0),dxfattribs={"layer":"WALLS"})
    doc.saveas(path)

def checkpoint(name,digest,key):
    import torch
    src=ROOT/"weights"/name
    with src.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() not in (digest, WEIGHTS[name]):raise ValueError("Invalid checkpoint "+name)
    return torch.load(src,map_location="cpu",weights_only=True)[key]

def mask_rcnn(im,dest,device,method):
    import model_inst as m
    from mask_lab import detect,parts
    m.seed(m.SEED)
    model=m.build(False)
    model.load_state_dict(checkpoint("mask.pth","67f13084b126f668e9eaf16f5c41aac0302bc726e626bb37c813d18c1bd75248","model"))
    model=model.eval().to(device)
    source={}
    for angle in ([0] if method=="single" else [0,90,180,270]):
        rotated=im.rotate(angle,expand=True)
        items=detect(model,rotated,1600)
        source[f"r{angle}_1600"]=[parts(mask,bbox,score,angle,(0,0),im.size) for bbox,mask,score in items if score>=.75]
    if method=="single":
        shapes=[union_all([geometry(part) for part in obj["parts"]]) for obj in source["r0_1600"] if obj["parts"]]
        export(shapes,dest/"mask.dxf",im.height)
    else:
        from support_rot import save
        rows=[dict(name=k,size=im.size[::-1] if k in ["r90_1600","r270_1600"] else im.size,offset=[0,0],walls=v) for k,v in source.items()]
        save(dict(size=im.size,results=rows),dest/"mask.dxf")

def cubicasa(im,dest,device):
    import torch
    from scipy import stats
    import post_prosessing as post
    from hg_model import hg_furukawa_original
    post.stats=SimpleNamespace(mode=partial(stats.mode,keepdims=True))
    model=hg_furukawa_original(44)
    model.load_state_dict(checkpoint("cubi.pkl","dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2","model_state"))
    model=model.eval().to(device)
    fac=min(1.,1600/max(im.size));size=tuple(max(1,round(fac*d)) for d in im.size)
    rgb=np.array(im.resize(size,Image.Resampling.LANCZOS))
    x=torch.from_numpy(rgb).permute(2,0,1)[None].to(device).float()/127.5-1
    w,h=size;x=torch.nn.functional.pad(x,(0,(-w)%64,0,(-h)%64),value=1.)
    with torch.inference_mode():
        raw=model(x)[:,:,:h,:w].cpu()
        heat,rooms,icons=post.split_prediction(raw,(h,w),[21,12,11])
    np.savez_compressed(dest/"maps.npz",wall=np.uint8(np.clip(rooms[2]*255,0,255)),room_ids=np.uint8(rooms.argmax(axis=0)),open_prob=np.uint8(np.clip((icons[1]+icons[2])*255,0,255)),junctions=np.uint8(np.clip(heat[:13].max(axis=0)*255,0,255)))
    polys,types,_,_=post.get_polygons([heat,rooms,icons],.4,[1,2])
    data=dict(width=w,height=h,walls=[],openings=[],types=[],typed=[])
    for poly,typ in zip(polys,types,strict=True):
        k=int(typ["class"])
        if typ["type"]=="wall" and k==2:data["walls"].append(poly.tolist())
        if typ["type"]=="icon" and k in (1,2):
            data["openings"].append(poly.tolist());data["types"].append(k);data["typed"].append([k,poly.tolist()])
    (dest/"polygons.json").write_text(json.dumps(data,indent=2))
    scale=np.array(im.size)/np.array(size)
    cuts=union_all([clean(np.asarray(p)*scale) for p in data["openings"]])
    shapes=[clean(np.asarray(p)*scale).difference(cuts) for p in data["walls"]]
    export(shapes,dest/"cubi.dxf",im.height)

def run(args,work):
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with Image.open(args.scan) as f:
        rgba=ImageOps.exif_transpose(f).convert("RGBA")
        im=Image.alpha_composite(Image.new("RGBA",rgba.size,"white"),rgba).convert("RGB")
    if min(im.size)<64:raise ValueError("Input must be at least 64 px along both axes")
    cv2.setNumThreads(2);cv2.setRNGSeed(0)
    start=time.monotonic();timing={}
    deskew=None
    if args.deskew:
        from deskew import estimate
        rgb=np.asarray(im)
        angle=estimate(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
        w,h=im.size
        M=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1)
        if angle:
            im=Image.fromarray(cv2.warpAffine(rgb,M,(w,h),flags=cv2.INTER_LINEAR,borderValue=(255,255,255)))
        deskew=dict(angle=angle,size=[w,h],coordinates="image pixels, Y down",input_to_aligned=M.tolist(),aligned_to_input=cv2.invertAffineTransform(M).tolist())
        cv2.setRNGSeed(0)
    gray=im.convert("L")
    src=work/"scan.png";gray.save(src)
    subprocess.run([sys.executable,ROOT.parent/"scan.py",src,work/"trace","--mode","stroke"],check=True)
    timing["trace"]=round(time.monotonic()-start,3)
    mask=cubi=None;device="geometry"
    if args.mode!="geometry":
        import torch
        device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
        torch.set_num_threads(max(1,min(6,(os.cpu_count() or 2)//2)))
        torch.set_num_interop_threads(1)
        for fn,extra in [(mask_rcnn,[args.mode]),(cubicasa,[])]:
            t=time.monotonic();print("Running",fn.__name__,device,flush=True)
            fn(im,work,device,*extra)
            timing[fn.__name__]=round(time.monotonic()-t,3)
        mask=work/"mask.dxf";cubi=work/"cubi.dxf"
    words=[]
    if args.windows_ocr:
        from ocr_words import read_words
        words=read_words(gray,ROOT/"code/ocr.ps1")
        (work/"words.json").write_text(json.dumps(words,ensure_ascii=False),encoding="utf-8")
    cv2.setRNGSeed(0)
    walls_path=args.out if args.walls_only else work/"structure.dxf"
    post_fit=None
    if mask and not args.no_fit:
        from corrector import load_weights,refine_local
        post_fit=partial(refine_local,model=load_weights(ROOT/"weights/fit-real.pt",device))
    import shape_guard
    info=shape_guard.make_complete(walls_path,np.asarray(gray),work/"trace/plan.dxf",mask,cubi,words,"energy",policy="shape" if mask else "baseline",post_fit=post_fit)
    if not args.walls_only:
        import semantics
        props=(work/"polygons.json",work/"maps.npz") if mask else (None,None)
        t=time.monotonic()
        semantic_path=work/"unnamed.dxf" if args.room_names else args.out
        info["semantic"],objects=semantics.extend(src,walls_path,semantic_path,*props,mode="hybrid",group=not args.no_group)
        timing["semantic"]=round(time.monotonic()-t,3)
        (work/"semantic.json").write_text(json.dumps(objects,ensure_ascii=False),encoding="utf-8")
        if args.room_names:
            from name_rooms import name_rooms
            start_names=time.monotonic()
            name_rooms(src,semantic_path,args.out,cache=work/"names",progress=print)
            timing["room_names"]=round(time.monotonic()-start_names,3)
    if deskew is not None:
        im.save(args.out.with_suffix(".aligned.png"))
        args.out.with_suffix(".alignment.json").write_text(json.dumps(deskew,indent=2))
        info["deskew"]=deskew
    info.update(mode=args.mode,device=device,timing=timing,total_seconds=round(time.monotonic()-start,3),source_size=im.size)
    (work/"run.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("scan",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a.add_argument("--mode",choices=["single","geometry","rotations"],default="rotations")
    a.add_argument("--walls-only",action="store_true",help="Skip the room and opening blocks")
    a.add_argument("--room-names",action="store_true",help="Read room labels with local Ollama. Requires qwen3-vl:8b-instruct")
    a.add_argument("--no-fit",action="store_true",help="Disable local neural edge correction")
    a.add_argument("--no-group",action="store_true",help="Leave original opening strokes in place")
    a.add_argument("--windows-ocr",action="store_true")
    a.add_argument("--deskew",action="store_true",help="Correct a small tilt. Save the aligned PNG and coordinate transform beside the DXF")
    a.add_argument("--inspect",type=Path,help="New directory for all intermediate files")
    args=a.parse_args()
    if args.out.suffix.lower()!=".dxf" or args.out.exists():a.error("Choose a new .dxf output file")
    if args.room_names and args.walls_only:a.error("--room-names requires room geometry")
    if args.room_names and args.out.with_suffix(".rooms.csv").exists():a.error("Choose a new output basename")
    if args.deskew and any(args.out.with_suffix(f).exists() for f in (".aligned.png",".alignment.json")):a.error("Alignment files already exist")
    if args.mode != "geometry":
        required = ["mask.pth", "cubi.pkl"] + ([] if args.no_fit else ["fit-real.pt"])
        if any(not (ROOT / "weights" / f).is_file() for f in required):
            a.error("Missing weights. Run python plus/get_weights.py or select --mode geometry.")
    if args.inspect:
        args.inspect.mkdir(parents=True,exist_ok=False)
        run(args,args.inspect)
    else:
        with tempfile.TemporaryDirectory() as tmp:run(args,Path(tmp))
