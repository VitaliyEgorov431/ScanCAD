"""Optional French room names for ScanCAD v6. All recognition uses local Ollama."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import time
import unicodedata
import urllib.request
from urllib.parse import urlsplit

import ezdxf
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from shapely.geometry import Polygon,Point

DEFAULT_MODEL = "qwen3-vl:8b-instruct"
DEFAULT_URL = "http://127.0.0.1:11434"



def room_polygons(doc):
    results=[]
    for ref in doc.modelspace().query('INSERT[layer=="ROOMS"]'):
        exterior=[];holes=[]
        for obj in ref.virtual_entities():
            if obj.dxftype()!="LWPOLYLINE":continue
            ring=[(float(x),float(-y)) for x,y in obj.get_points("xy")]
            if obj.dxf.layer=="ROOM_VOID":holes.append(ring)
            else:exterior.append(ring)
        if len(exterior)!=1:raise ValueError('Expected one room outline per block')
        poly=Polygon(exterior[0],holes)
        if not poly.is_valid:raise ValueError('Invalid room polygon')
        results.append((ref,poly))
    return results


def render(src,poly,wide=False):
    x,y,X,Y=poly.bounds
    scale=max(X-x,Y-y)
    padding=max(8.,scale*(.24 if wide else .045))
    l,t=int(x-padding),int(y-padding)
    r,b=int(X+padding+.99),int(Y+padding+.99)
    snippet=src.crop((l,t,r,b))
    alpha=Image.new("L",snippet.size,0)
    pen=ImageDraw.Draw(alpha)
    for code,ring in [(255,poly.exterior),*((0,z) for z in poly.interiors)]:
        pen.polygon([(a-l,c-t) for a,c in ring.coords],fill=code)
    if wide:
        lower=Image.blend(snippet,Image.new("RGB",snippet.size,"white"),.67)
    else:lower=Image.new("RGB",snippet.size,"white")
    crop=Image.composite(snippet,lower,alpha)
    if wide:
        pen=ImageDraw.Draw(crop)
        pen.line([(a-l,c-t) for a,c in poly.exterior.coords],fill="#00868a",width=max(1,int(scale*.004)))
    k=820/max(crop.size)
    crop=crop.resize(tuple(max(1,round(z*k)) for z in crop.size),Image.Resampling.LANCZOS)
    return ImageOps.expand(crop,border=18,fill="white")


def canonical(text):
    s=unicodedata.normalize("NFKD",text.upper())
    return "".join(x for x in s if x.isascii() and x.isalnum())


def family(text):return re.sub(r"[0-9]+$","",canonical(text))


def clean(raw):
    # Apply only mechanical rules. Do not look up room types or spellings.
    label=raw.strip().upper()
    label=re.sub(r"\s*\d+[.,]\d+\s*(M[²2]?)?.*$","",label)
    label=re.sub(r"\s+[0-9]+\s*M[²2]?\s*$","",label)
    label=re.sub(r"\s+"," ",label).strip(" .:-")
    if not 2<=len(family(label))<=32 or len(label)>40:return ""
    if not re.fullmatch(r"[A-ZÀ-ÜŒÆ0-9. /'+-]+",label):return ""
    if re.search(r"\d{3}|\d+[A-Z]",label):return ""
    if label in ("NONE","NULL","N/A","UNKNOWN","EMPTY","NOT VISIBLE"):return ""
    return label


def ocr_tokens(doc):
    tokens=[]
    for ent in doc.modelspace().query("TEXT"):
        if ent.dxf.layer not in ("OCR_TEXT","OCR_CHECK"):continue
        x,y,_=ent.dxf.insert
        txt=ent.dxf.text.strip()
        h=ent.dxf.height;w=ent.dxf.width*len(txt)*h*.77
        theta=-np.deg2rad(ent.dxf.rotation)
        axis=np.array([np.cos(theta),np.sin(theta)])
        normal=np.array([-axis[1],axis[0]])
        origin=np.asarray([x,-y],float)
        center=origin+axis*.5*w-normal*.5*h
        tokens.append(dict(raw=txt,origin=origin,center=center,axis=axis,normal=normal,h=h,w=w,
                           stable=ent.dxf.layer=="OCR_TEXT",handle=ent.dxf.handle))
    return tokens


def refined(tokens,poly):
    candidates=[]
    extent=max(poly.bounds[2]-poly.bounds[0],poly.bounds[3]-poly.bounds[1])
    for t in tokens:
        word=clean(t["raw"])
        if not word:continue
        center=Point(t["center"])
        if not poly.contains(center):continue
        side=[]
        for nxt in tokens:
            if not re.fullmatch(r"[0-9]{1,2}",nxt["raw"]):continue
            delta=nxt["origin"]-t["origin"]
            err=abs(delta@t["normal"])/t["h"]
            gap=(delta@t["axis"]-t["w"])/t["h"]
            if err<=.35 and -.5<=gap<=1.35 and .65<=nxt["h"]/t["h"]<=1.55:
                side.append((err+abs(gap)*.25,nxt["raw"]))
        if side and not any(c.isdigit() for c in word):word+=" "+min(side)[1]
        rank=center.distance(poly.centroid)/max(1.,extent)+(.0 if t["stable"] else .17)
        candidates.append((rank,word,t["handle"]))
    return min(candidates)[1] if candidates else ""


def consensus(values,ocr):
    votes=Counter(canonical(x) for x in values)
    best=max(votes.values())
    winners=[s for s,n in votes.items() if n==best]
    if best>=2 and len(winners)==1:
        if not winners[0]:return "","empty"
        return next(x for x in values if canonical(x)==winners[0]),"agreement"
    return ocr,"ocr_fallback"



class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Ollama redirects are disabled")


def endpoint_root(url):
    u=urlsplit(url)
    if (u.scheme!="http" or u.hostname not in ("127.0.0.1","localhost","::1")
        or u.username or u.password or u.query or u.fragment or u.path not in ("","/")):
        raise ValueError("Use a local HTTP root such as http://127.0.0.1:11434")
    if not u.port:raise ValueError("Supply the local Ollama port")
    return url.rstrip("/")


def read_label(crop,wide,endpoint,model,cache,timeout):
    schema={"type":"object","properties":{"label":{"type":"string"}},"required":["label"]}
    where=("The target room is inside the teal polygon. Ignore all faded text outside it." if wide
           else "The image contains one predicted room. Its surroundings have been removed.")
    prompt=("Read the French room name printed on this architectural plan. "+where+
            " Transcribe just one visible room name in uppercase, preserving its actual abbreviated spelling "
            "and any room number. Prefer the main room over nearby small cabinets. Ignore dimensions, areas, "
            "drawing marks and furniture. Never infer the function from a symbol. If no room name can be "
            "read, return an empty string. Return JSON with field label only.")
    buf=io.BytesIO()
    crop.save(buf,format="PNG")
    body=dict(model=model,stream=False,think=False,format=schema,keep_alive="15m",
              messages=[dict(role="user",content=prompt,images=[base64.b64encode(buf.getvalue()).decode()])],
              options=dict(temperature=0,seed=431,num_ctx=8192,num_predict=65))
    payload=json.dumps(body).encode("utf-8")
    target=None
    if cache:
        target=cache/(hashlib.sha256(payload).hexdigest()+".json")
        if target.is_file():
            saved=json.loads(target.read_text(encoding="utf-8"))
            if isinstance(saved.get("label"),str):return saved["label"]
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    req=urllib.request.Request(endpoint+"/api/chat",data=payload,headers={"Content-Type":"application/json"})
    for attempt in range(3):
        try:
            with client.open(req,timeout=timeout) as response:
                data=json.loads(response.read())
            label=json.loads(data["message"]["content"])["label"]
            if not isinstance(label,str):raise ValueError("Invalid text response")
            if target:
                tmp=target.with_suffix(".tmp")
                tmp.write_text(json.dumps({"label":label,"model":model},ensure_ascii=False),encoding="utf-8")
                tmp.replace(target)
            return label
        except (OSError,ValueError,KeyError,TypeError) as err:
            if attempt==2:
                raise RuntimeError(f"Ollama request failed on {endpoint}. Verify the local port and model {model}.") from err
            time.sleep(3+3*attempt)


def drawing_signature(doc):
    return [(e.dxf.handle,e.dxftype(),e.dxf.layer) for e in doc.modelspace()]


def text_for(key,label):
    code="R"+key.split("_")[-1]
    return code+("  "+label if label else "")


def name_rooms(scan,source,output,*,url=DEFAULT_URL,model=DEFAULT_MODEL,cache=None,timeout=600,progress=None):
    """Write a new DXF and a companion .rooms.csv. Existing destinations are refused."""
    endpoint=endpoint_root(url)
    scan=Path(scan).resolve();source=Path(source).resolve();output=Path(output).resolve()
    report=output.with_suffix(".rooms.csv")
    if output.suffix.lower()!=".dxf" or source.suffix.lower()!=".dxf":
        raise ValueError("The source and output drawings must have .dxf extensions")
    for p in (output,report):
        if p.exists() or p in (source,scan):raise FileExistsError(f"Choose a new destination: {p}")
    if not model.strip():raise ValueError("Choose a local Ollama vision model")
    if cache:
        cache=Path(cache).resolve();cache.mkdir(parents=True,exist_ok=True)
    with Image.open(scan) as src:
        rgba=ImageOps.exif_transpose(src).convert("RGBA")
        image=Image.alpha_composite(Image.new("RGBA",rgba.size,"white"),rgba).convert("RGB")
    doc=ezdxf.readfile(source)
    audit=doc.audit()
    if audit.has_errors or audit.fixes:raise ValueError("Input DXF requires an audit repair")
    before=drawing_signature(doc)
    surfaces=room_polygons(doc)
    if not surfaces:raise ValueError("Expected ScanCAD v6 room INSERTs on layer ROOMS")
    keys=set()
    for ref,poly in surfaces:
        key=ref.dxf.name
        if (key in keys or not re.fullmatch(r"ROOM_[0-9]+",key) or len(ref.block().query("TEXT"))!=1):
            raise ValueError(f"Unexpected v6 room block structure: {key}")
        keys.add(key)
        if ref.has_attrib("ROOM_READ") or ref.has_attrib("READ_METHOD"):
            raise ValueError("Use the original v6 DXF before room recognition")
        l,t,r,b=poly.bounds
        if l < -3 or t < -3 or r > image.width+3 or b > image.height+3:
            raise ValueError("Room coordinates outside the source scan. Use the same pixel scale and orientation.")
    tokens=ocr_tokens(doc)
    rows=[]
    for i,(ref,poly) in enumerate(surfaces,1):
        key=ref.dxf.name
        if progress:progress(f"{i}/{len(surfaces)}  {key}")
        ocr=ref.get_attrib_text("OCR_WORD","")
        fallback=refined(tokens,poly)
        raw=[read_label(render(image,poly,wide),wide,endpoint,model,cache,timeout) for wide in (False,True)]
        label,method=consensus([clean(v) for v in raw],fallback)
        rows.append(dict(room=key,original=ocr,ocr_center=fallback,tight=raw[0],wide=raw[1],
                         selected=label,method=method,model=model))
        for tag,value in (("ROOM_READ",label),("READ_METHOD",method)):
            ref.add_attrib(tag,str(value),ref.dxf.insert,dxfattribs={"flags":1,"height":3,"layer":"ROOMS"})
        text=ref.block().query("TEXT")[0]
        value=text_for(key,label)
        width=poly.bounds[2]-poly.bounds[0]
        text.dxf.height=max(2.,min(text.dxf.height,width*.67/max(3,len(value)*.70)))
        text.dxf.text=value
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix="room-read-",dir=output.parent) as tmpdir:
        temporary=Path(tmpdir)/output.name
        doc.saveas(temporary)
        fresh=ezdxf.readfile(temporary)
        audit=fresh.audit()
        if audit.has_errors or audit.fixes or drawing_signature(fresh)!=before:
            raise ValueError("Post-save DXF verification failed")
        for (ref,p),(original,geometry),row in zip(room_polygons(fresh),surfaces,rows,strict=True):
            if (ref.dxf.name!=row["room"] or not p.equals_exact(geometry,1e-8)
                or ref.get_attrib_text("OCR_WORD","")!=row["original"]
                or ref.get_attrib_text("ROOM_READ","")!=row["selected"]
                or ref.get_attrib_text("READ_METHOD","")!=row["method"]
                or ref.block().query("TEXT")[0].dxf.text!=text_for(row["room"],row["selected"])):
                raise ValueError(f"Post-save room mismatch: {row['room']}")
        tmpcsv=Path(tmpdir)/report.name
        with tmpcsv.open("w",encoding="utf-8-sig",newline="") as src:
            writer=csv.DictWriter(src,fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k:("'"+v if v.lstrip().startswith(("=","+","-","@")) else v) for k,v in row.items()})
        if output.exists() or report.exists():raise FileExistsError("Output already present")
        temporary.rename(output)
        tmpcsv.rename(report)
    return dict(rooms=len(rows),named=sum(bool(r["selected"]) for r in rows),
                output=str(output),report=str(report),methods=dict(Counter(r["method"] for r in rows)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan",required=True,type=Path,help="Exact raster used to construct the DXF")
    parser.add_argument("--input",required=True,type=Path,help="ScanCAD v6 DXF with room blocks")
    parser.add_argument("--output",required=True,type=Path,help="New destination DXF")
    parser.add_argument("--url",default=DEFAULT_URL,help="Local Ollama HTTP root")
    parser.add_argument("--model",default=DEFAULT_MODEL)
    parser.add_argument("--cache",type=Path,help="Optional cache directory for resuming interrupted requests")
    parser.add_argument("--timeout",type=int,default=600,help="Seconds per request")
    args=parser.parse_args()
    try:
        result=name_rooms(args.scan,args.input,args.output,url=args.url,model=args.model,cache=args.cache,
                          timeout=args.timeout,progress=lambda message:print(message,flush=True))
    except Exception as exc:
        parser.exit(1,f"Room recognition failed: {exc}\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
