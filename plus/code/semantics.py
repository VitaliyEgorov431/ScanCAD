"""Extend a ScanCAD v5 drawing with editable room, door and window blocks."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import tempfile

import cv2
import ezdxf
import numpy as np
from shapely.geometry import LineString,Polygon,Point,mapping
from shapely import STRtree
from shapely.ops import unary_union

from convert import image_gray,read_walls,signature
from openings import find_openings
from rooms import rooms,assign_names,side_rooms


APP="PLANLINK"
ORIGINAL=("DRAWING","DETAILS","LABEL_STROKES")
TRACES=("WALL_TRACES","DOOR_TRACES","WINDOW_TRACES")
OBJECTS={"ROOM":"ROOMS","DOOR":"DOORS","WINDOW":"WINDOWS","OPENING":"OPENING_REVIEW"}


def stroke_signature(entity):
    if entity.dxftype()=="LWPOLYLINE":
        return "path",bool(entity.closed),tuple(tuple(p) for p in entity.get_points("xyseb"))
    return signature(entity)


def all_strokes(doc):
    result=Counter()
    for entity in doc.modelspace():
        if entity.dxf.layer in ORIGINAL:
            result[stroke_signature(entity)]+=1
        if entity.dxftype()=="INSERT" and entity.dxf.layer in TRACES:
            # An identity insert leaves original coordinates unchanged. Inspect the
            # stored entities directly: virtual_entities converts some ARC angles
            # by a full turn even when the transform is exactly the identity.
            identity=(tuple(entity.dxf.insert)==(0.,0.,0.) and entity.dxf.rotation==0 and
                      entity.dxf.xscale==entity.dxf.yscale==entity.dxf.zscale==1 and
                      tuple(entity.dxf.extrusion)==(0.,0.,1.) and tuple(entity.block().block.dxf.base_point)==(0.,0.,0.))
            for child in (entity.block() if identity else entity.virtual_entities()):
                result[stroke_signature(child)]+=1
    return result


def xy(point):
    return float(point[0]),-float(point[1])


def attr(ref,name,value):
    # Native invisible ATTRIB values are visible in block properties and attribute editors.
    ref.add_attrib(name,str(value)[:180],ref.dxf.insert,dxfattribs={"flags":1,"height":3,"layer":ref.dxf.layer})


def add_base(doc,kind,key,poly,anchor):
    block=doc.blocks.new(key)
    for ring,layer in [(poly.exterior,"0"),*((r,"ROOM_VOID") for r in poly.interiors)]:
        coords=[xy(np.array(pt)-anchor) for pt in list(ring.coords)[:-1]]
        block.add_lwpolyline(coords,close=True,dxfattribs={"layer":layer})
    ref=doc.modelspace().add_blockref(block.name,xy(anchor),dxfattribs={"layer":OBJECTS[kind]})
    attr(ref,"ID",key)
    return block,ref


def add_room(doc,room,idx,side):
    anchor=np.array(room.poly.representative_point().coords[0])
    key=f"ROOM_{idx+1:03}"
    block,ref=add_base(doc,"ROOM",key,room.poly,anchor)
    attr(ref,"AREA_PX2",round(room.poly.area,2))
    attr(ref,"CLASS_ID",room.category)
    attr(ref,"SOURCE",room.source)
    attr(ref,"OCR_WORD",room.name)
    name=f"R{idx+1:03}"+("  "+room.name if room.name else "")
    x,y,X,Y=room.poly.bounds
    size=min(side*.0060,(Y-y)*.15,(X-x)*.67/max(3,len(name)*.70))
    block.add_text(name,dxfattribs={"height":max(2.,size),"layer":"0"}).set_placement(
        (0,0),align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
    return ref


def add_symbol(doc,item,idx,wall_refs,room_refs,adjacent):
    key=f"{item.kind}_{idx:03}"
    block,ref=add_base(doc,item.kind,key,item.poly(),item.center)
    attr(ref,"WIDTH_PX",round(item.length,2))
    attr(ref,"DEPTH_PX",round(item.depth,2))
    attr(ref,"SOURCE",item.origin)
    attr(ref,"WALL_IDS",",".join(wall_refs[k].dxf.name for k in item.contact))
    attr(ref,"ROOM_IDS",",".join(room_refs[k].dxf.name for k in adjacent))
    links=[(1000,key),(1000,item.origin)]
    for k in item.contact:links.extend([(1000,"WALL"),(1005,wall_refs[k].dxf.handle)])
    for k in adjacent:links.extend([(1000,"ROOM"),(1005,room_refs[k].dxf.handle)])
    ref.set_xdata(APP,links)
    if item.kind=="DOOR" and item.arc is not None:
        hinge=np.array(item.arc["hinge"])
        start=np.array(item.arc["points"][0]);stop=np.array(item.arc["points"][-1])
        a,b=[math.degrees(math.atan2(hinge[1]-p[1],p[0]-hinge[0]))%360 for p in (start,stop)]
        if (b-a)%360>180:a,b=b,a
        block.add_arc(xy(hinge-item.center),item.arc["radius"],a,b)
        block.add_line(xy(hinge-item.center),xy(stop-item.center))
        attr(ref,"ARC","SUPPORTED")
    elif item.kind=="DOOR":
        attr(ref,"ARC","UNKNOWN")
    if item.kind=="WINDOW" and item.frame:
        for offset in item.frame:
            start=item.normal*offset-item.axis*item.length*.5
            end=item.normal*offset+item.axis*item.length*.5
            block.add_line(xy(start),xy(end))
    return ref


def selection_zone(item):
    if item.kind=="WINDOW":
        return item.poly(extra=1.5,thicker=1.)
    if item.kind=="DOOR" and item.arc is not None:
        arc=item.arc
        tol=max(2.,item.length*.028)
        return unary_union([item.poly(extra=1.,thicker=1.),LineString(arc["points"]).buffer(tol),
                            LineString([arc["hinge"],arc["points"][-1]]).buffer(tol)])
    return item.poly(extra=1.,thicker=1.)


def assign_strokes(doc,items,symbol_refs):
    """Translate neither the original entities nor their coordinates when grouping."""
    zones=[selection_zone(item) for item in items]
    tree=STRtree(zones)
    ms=doc.modelspace()
    bags=[[] for _ in items]
    for entity in list(ms):
        if entity.dxf.layer not in ("DRAWING","DETAILS"):continue
        typ=entity.dxftype()
        if typ=="LINE":
            pts=[(p.x,-p.y) for p in (entity.dxf.start,entity.dxf.end)]
        elif typ=="ARC":
            pts=[(p.x,-p.y) for p in entity.flattening(.35)]
        elif typ=="LWPOLYLINE" and not entity.closed:
            pts=[(p[0],-p[1]) for p in entity.get_points("xy")]
        else:continue
        if len(pts)<2:continue
        stroke=LineString(pts)
        if stroke.length<3:continue
        options=[]
        for j in tree.query(stroke,predicate="intersects"):
            item=items[j]
            if item.kind=="OPENING" or stroke.length>item.length*1.78:continue
            score=stroke.intersection(zones[j]).length/stroke.length
            if score>=.86:options.append((score+.05*item.confidence,int(j)))
        if options:bags[max(options)[1]].append(entity)
    linked=0;count=0
    for i,bag in enumerate(bags):
        if not bag:continue
        symbol=symbol_refs[i]
        block=doc.blocks.new("TRACE_"+symbol.dxf.name)
        for entity in bag:
            original=entity.dxf.layer
            ms.move_to_layout(entity,block)
            entity.dxf.layer="0"
            entity.set_xdata(APP,[(1000,"ORIGINAL"),(1000,original)])
        ref=ms.add_blockref(block.name,(0.,0.),dxfattribs={"layer":items[i].kind+"_TRACES"})
        ref.set_xdata(APP,[(1000,"SYMBOL"),(1005,symbol.dxf.handle)])
        links=[tuple(tag) for tag in symbol.get_xdata(APP)]
        symbol.set_xdata(APP,links+[(1000,"TRACES"),(1005,ref.dxf.handle)])
        count+=len(bag);linked+=1
    return count,linked


def from_dxf(doc):
    """Read back the actual closed footprints for independent semantic tests."""
    result={"rooms":[],"openings":[]}
    for ref in doc.modelspace().query("INSERT"):
        if ref.dxf.layer not in OBJECTS.values():continue
        kind=next(k for k,v in OBJECTS.items() if v==ref.dxf.layer)
        parts=[];holes=[];arcs=0
        for entity in ref.virtual_entities():
            if entity.dxftype()=="ARC":arcs+=1
            if entity.dxftype()!="LWPOLYLINE" or not entity.closed:continue
            points=[(x,-y) for x,y in entity.get_points("xy")]
            (holes if entity.dxf.layer=="ROOM_VOID" else parts).append(points)
        if len(parts)!=1:raise ValueError("Unexpected semantic block topology")
        poly=Polygon(parts[0],holes)
        if not poly.is_valid or poly.area<=0:raise ValueError(f"Invalid semantic footprint in {ref.dxf.name}")
        values={a.dxf.tag:a.dxf.text for a in ref.attribs}
        result["rooms" if kind=="ROOM" else "openings"].append(dict(
                kind=kind,handle=ref.dxf.handle,attributes=values,arc=bool(arcs),poly=mapping(poly)))
    return result


def extend(scan,drawing,out,predictions=None,maps=None,mode="hybrid",group=True):
    gray=image_gray(scan)
    size=gray.shape[::-1]
    walls=read_walls(drawing,size[1],"WALL_MATERIAL","top")
    doc=ezdxf.readfile(drawing)
    if doc.audit().has_errors:raise ValueError("Source drawing failed audit")
    if doc.appids.has_entry(APP):raise ValueError("Use a fresh ScanCAD v5 drawing")
    doc.appids.new(APP)
    original=all_strokes(doc)
    wall_refs=list(doc.modelspace().query('INSERT[layer=="WALL_MATERIAL"]'))
    layer_colors={"DOORS":32,"WINDOWS":151,"ROOMS":94,"OPENING_REVIEW":12,"ROOM_VOID":94}
    for name,color in layer_colors.items():doc.layers.new(name,dxfattribs={"color":color}).off()
    for name in ("DOOR_TRACES","WINDOW_TRACES"):doc.layers.new(name,dxfattribs={"color":7})
    openings=find_openings(gray,walls,predictions,mode=mode)
    room_mode="maps" if mode=="predictions" else mode
    areas=rooms(size,walls,openings,maps,mode=room_mode)
    assign_names(areas,doc)
    room_refs=[add_room(doc,area,i,max(size)) for i,area in enumerate(areas)]
    tree=STRtree([r.poly for r in areas]) if areas else None
    symbol_refs=[]
    counts=Counter()
    for item in openings:
        counts[item.kind]+=1
        nearby=side_rooms(item,areas,tree,max(size))
        ref=add_symbol(doc,item,counts[item.kind],wall_refs,room_refs,nearby)
        symbol_refs.append(ref)
    if group:
        grouped,linked=assign_strokes(doc,openings,symbol_refs)
    else:grouped=linked=0
    out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        partial=Path(tmp)/"drawing.dxf"
        doc.saveas(partial)
        read=ezdxf.readfile(partial)
        audit=read.audit()
        if audit.has_errors or audit.fixes:raise ValueError("Semantic drawing failed DXF audit")
        if all_strokes(read)!=original:raise ValueError("Source strokes changed")
        reloaded=read_walls(partial,size[1],"WALL_MATERIAL","top")
        if any(a.symmetric_difference(b).area>1e-5 for a,b in zip(walls,reloaded,strict=True)):
            raise ValueError("Wall material changed")
        checked=from_dxf(read)
        for group_name,objects in [("rooms",[r.poly for r in areas]),("openings",[s.poly() for s in openings])]:
            from shapely.geometry import shape
            for before,after in zip(objects,checked[group_name],strict=True):
                if before.symmetric_difference(shape(after["poly"])).area>1e-5:
                    raise ValueError("The semantic footprint changed during DXF export")
        for ref in read.modelspace().query("INSERT"):
            if ref.has_xdata(APP):
                for code,value in ref.get_xdata(APP):
                    if code==1005 and value not in read.entitydb:raise ValueError("Broken block link")
        if out.exists():raise FileExistsError(out)
        partial.replace(out)
    return dict(rooms=len(areas),doors=counts["DOOR"],windows=counts["WINDOW"],unclassified=counts["OPENING"],
                grouped_strokes=grouped,linked_symbols=linked,original_strokes=sum(original.values()),
                native_arcs=sum(r["arc"] for r in checked["openings"]),
                named_rooms=sum(bool(r.name) for r in areas),walls=len(walls),
                unchanged_strokes=True,unchanged_walls=True,audit_errors=0,audit_fixes=0),checked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("scan","drawing","out"):parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--predictions",type=Path,help="CubiCasa opening JSON")
    parser.add_argument("--maps",type=Path,help="CubiCasa NPZ with room_ids")
    parser.add_argument("--mode",choices=("predictions","geometry","hybrid"),default="hybrid")
    parser.add_argument("--no-group",action="store_true",help="Leave all source stroke groups untouched")
    parser.add_argument("--geometry-json",type=Path,help="Optional semantic geometry re-read from the DXF")
    args=parser.parse_args()
    for path in (args.out,args.geometry_json):
        if path and path.exists():parser.error("Choose a new file for every output")
    if args.geometry_json and args.out.resolve()==args.geometry_json.resolve():parser.error("Choose distinct output paths")
    if args.mode=="predictions" and (not args.maps or not args.predictions):parser.error("Both CubiCasa inputs are required")
    cv2.setNumThreads(2)
    info,objects=extend(args.scan,args.drawing,args.out,args.predictions,args.maps,args.mode,not args.no_group)
    if args.geometry_json:
        args.geometry_json.parent.mkdir(exist_ok=True,parents=True)
        args.geometry_json.write_text(json.dumps(objects,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__=="__main__":main()
