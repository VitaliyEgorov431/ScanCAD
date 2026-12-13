"""Use the existing Scan-to-CAD Windows OCR adapter and reconcile three views."""
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

from PIL import Image,ImageOps


def starts(side,maximum=3600):
    if side<=maximum:
        return [0]
    n=math.ceil((side-maximum)/(maximum-300))
    return [round(i*(side-maximum)/n) for i in range(n+1)]


def normalized(text):
    return unicodedata.normalize("NFKC",text).replace(" ","").casefold()


def overlap(a,b):
    l,t,r,d=a
    x,y,X,Y=b
    return max(0,min(r,X)-max(l,x))*max(0,min(d,Y)-max(t,y))/max(1,(r-l)*(d-t)+(X-x)*(Y-y)-max(0,min(r,X)-max(l,x))*max(0,min(d,Y)-max(t,y)))


def read_words(image,adapter):
    with tempfile.TemporaryDirectory() as work:
        tiles=Path(work)/"tiles";tiles.mkdir()
        meta={}
        for rot in (0,90):
            page=image if not rot else image.transpose(Image.Transpose.ROTATE_270)
            for f in (1.,1.65):
                w,h=round(page.width*f),round(page.height*f)
                scaled=page.resize((w,h),Image.Resampling.LANCZOS)
                for y in starts(h):
                    for x in starts(w):
                        name=f"tile{len(meta)}";view=scaled.crop((x,y,min(w,x+3600),min(h,y+3600)))
                        meta[name]=(rot,f,x,y)
                        view.save(tiles/(name+".png"))
        subprocess.run(["powershell.exe","-NoProfile","-File", str(Path(adapter).resolve()),work],check=True)
        path=Path(work)/"ocr.csv"
        if not path.is_file():return []
        candidates=[]
        with path.open(encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                rot,f,x,y=meta[row["tile"]]
                word=row["word"].strip()
                left=(x+float(row["x"]))/f;top=(y+float(row["y"]))/f
                width=float(row["w"])/f;height=float(row["h"])/f
                if width<4 or height<5 or height>max(page.size)*.08:continue
                if not any(c.isalnum() for c in word):continue
                if rot:
                    box=[top,image.height-left-width,top+height,image.height-left]
                    anchor=[top+height,-image.height+left]
                else:
                    box=[left,top,left+width,top+height]
                    anchor=[left,-top-height]
                candidates.append(dict(word=word,box=box,anchor=anchor,rotation=rot,width=width,height=height,factor=f))
    for row in candidates:
        row["stable"]=any(p["rotation"]==row["rotation"] and p["factor"]!=row["factor"]
                          and normalized(p["word"])==normalized(row["word"])
                          and overlap(p["box"],row["box"])>.40 for p in candidates)
    ranked=sorted(candidates,key=lambda v:(not v["stable"],-len(v["word"]),-v["factor"]))
    accepted=[]
    for row in ranked:
        if any(overlap(row["box"],p["box"])>.28 for p in accepted):continue
        if not row["stable"] and (len(row["word"])<2 or row["rotation"]==90):continue
        accepted.append(row)
    return accepted


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    adapter=root/"ocr"/"ocr.ps1"
    for scan in sorted((root/"inputs").glob("B*/scan.png")):
        image=Image.open(scan).convert("L")
        words=read_words(image,adapter)
        (scan.parent/"labels.json").write_text(json.dumps(words,ensure_ascii=False,indent=2),encoding="utf-8")
        print(scan.parent.name,len(words),sum(p["stable"] for p in words),flush=True)
