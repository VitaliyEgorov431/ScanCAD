"""ScanCAD 1.0. Run once per image."""
import sys,os,argparse,json,hashlib
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent/'common'))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import cv2,numpy as np,ezdxf
from a import run as A
from b import method as B,base,anchor,connect,refine,frame,door,jamb

def lines(arr):
    return [A.line(p,str(i)) for i,p in enumerate(arr)]

def checked(im,out):
    from c import method as C,bands,faces
    import solid
    solid.run(im,out)
    if not len(C.svg(out/'solid-auto.svg')[0]):return [],{}
    P=C.pool('L',out,im)
    records,P['accepted']=bands.inspect(P,im)
    P['faces']=faces.feature(P,im,records)
    marks=P['markers']
    ids,q,opts=C.choose('L',P,marks,'joint')
    ink=C.distance(im<180)
    lookup=dict(zip(ids,q))
    veto=set()
    for i,o in enumerate(P['options']):
        for k,end in o['moves']:
            a=P['elements'][k]['geometry'][end]
            b=lookup[k][end] if i in opts else o['point']
            if C.read(ink,C.sample([a,b])).max()>2:veto.add(('node',i))
    ids,q,opts=C.choose('L',P,marks,'checked',veto=veto)
    return lines(q),dict(ids=ids,moves=opts,veto=sorted(veto))

def extract(im,mode,out,guards):
    base.O=A.O=out
    A.gray=im
    layers={}
    log={}
    if mode=='mixed':
        from a.method import fixed
        layers['DRAWING'],layers['REVIEW_DOORS'],log['doors']=fixed()
    elif mode=='filled':
        e,m=B.filled(im)
        if not len(e):raise ValueError("No filled contours. Try stroke.")
        ed,log['wall_pairs'],rev,_=B.pairs(im,e)
        layers['WALLS']=A.rings(lines(ed))
        ops,_=B.gaps(im,m)
        ops,log['openings']=door.classify(im,ops)
        for (kind,l) in ops:
            if kind=='door':
                l,record=jamb.inner(im,m,l)
                log.setdefault('jamb',[]).append(record)
            layers.setdefault('MARK_'+kind.upper(),[]).append(A.line(l,str(len(log.get('intervals',[])))))
            log.setdefault('intervals',[]).append([kind,l])
        layers['REVIEW_B']=lines(rev)
        layers['ALT_C'],log['checked']=checked(im,out)
        from a.method import trace
        layers['ALT_TRACE']=trace()
    else:
        from a.test import source,prev
        E,raw,parts=source(im)
        arcs=prev(E,raw,parts) if E else []
        used={i for a in arcs for i in a['source_ids']}
        selected=[e for e in E if e['source_ids'][0] not in used]+arcs
        layers['DRAWING']=A.merge(selected,guards,nodes=True,raw=raw)[0] if E else []
        log['guards']=guards
        e=B.strokes(im)
        if len(e):
            ed,_,rev,_=B.pairs(im,e,True)
            n=len(ed)
            if n:
                ed,rev=anchor.extend(im,ed,rev)
                ed,log['snap']=connect.snap(im,ed)
                ed,_,extra,log['trim']=refine.refine(im,ed,n,True,True)
                ids,rm,log['frame']=frame.select(im,ed)
                layers['REVIEW_B']=lines(list(rev)+extra+list(ed[rm]))
                layers['WALLS']=lines(ed[ids])
                if ids:log['wall_pairs']=B.pairs(im,ed[ids],True)[1]
    return layers,log

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scan',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',required=True,choices=['filled','stroke','mixed'])
    p.add_argument('--mm-per-pixel',type=float)
    p.add_argument('--guards',type=Path,help='stroke only: automatic opening boxes in JSON')
    args=p.parse_args()
    scale=1 if args.mm_per_pixel is None else args.mm_per_pixel
    if not np.isfinite(scale) or scale<=0:p.error('invalid scale')
    buf=args.scan.read_bytes()
    im=cv2.imdecode(np.frombuffer(buf,np.uint8),0)
    if im is None or not np.any(im<180):p.error('empty or unreadable scan')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    np.random.seed(0)
    if args.guards and args.mode!='stroke':p.error('guards require stroke')
    guards=json.loads(args.guards.read_text('utf8')) if args.guards else []
    layers,log=extract(im,args.mode,out,guards)
    primary='WALLS' if args.mode=='filled' else 'DRAWING'
    if not layers[primary]:raise ValueError('No primary geometry. Try another mode.')
    doc=ezdxf.new('R2010')
    doc.units=0 if args.mm_per_pixel is None else 4
    m=doc.modelspace()
    flip=np.array([scale,-scale])
    for name,rows in layers.items():
        layer=doc.layers.new(name,dxfattribs={'color':7 if name==primary else 3})
        if name!=primary:layer.off()
        kw=dict(dxfattribs=dict(layer=name))
        for e in rows:
            g=e['geometry']
            if e['type']=='ARC':
                c,r,a,s=g
                obj=m.add_arc(c*flip,r*scale,np.degrees(a)%360,np.degrees(a+s)%360,**kw)
            elif e['type']=='LWPOLYLINE':
                obj=m.add_lwpolyline(g[:-1]*flip,close=True,**kw)
            else:obj=m.add_line(*(np.array(g)*flip),**kw)
            e['handle']=obj.dxf.handle
    from ezdxf import zoom
    zoom.extents(m)
    file=out/'plan.dxf'
    doc.saveas(file)
    check=ezdxf.readfile(file)
    audit=check.audit()
    assert not audit.errors and not audit.fixes
    assert len(check.modelspace())==sum(map(len,layers.values()))
    for name,rows in layers.items():
        assert check.layers.get(name).is_off()==(name!=primary)
        show=name in (primary,'WALLS','ALT_C')
        if show:canvas=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
        for e in rows:
            obj=check.entitydb[e['handle']]
            assert obj.dxftype()==e['type'] and obj.dxf.layer==name
            if e['type']=='ARC':
                t=np.deg2rad(obj.dxf.start_angle)
                s=np.deg2rad((obj.dxf.end_angle-obj.dxf.start_angle)%360)
                c=np.array(tuple(obj.dxf.center)[:2])/flip
                q=A.points(dict(type='ARC',geometry=[c,obj.dxf.radius/scale,t,s]))
                assert np.allclose(c,e['geometry'][0]) and np.isclose(s,e['geometry'][3])
            elif e['type']=='LWPOLYLINE':
                assert obj.closed
                q=np.array(obj.get_points('xy'))/flip
                q=np.vstack([q,q[0]])
            else:q=np.array([tuple(obj.dxf.start)[:2],tuple(obj.dxf.end)[:2]])/flip
            assert np.isfinite(q).all()
            ref=A.points(e)
            u,v=(q[[0,-1]],ref[[0,-1]]) if e['type']=='ARC' else (q,ref)
            assert np.allclose(u,v,rtol=0,atol=1e-5)
            if show:cv2.polylines(canvas,[np.rint(q).astype('int32')],False,(20,50,240),1,cv2.LINE_AA)
        if show:cv2.imencode('.png',canvas)[1].tofile(out/(name+'.png'))
    info=dict(mode=args.mode,primary=primary,mm_per_pixel=args.mm_per_pixel,shape=im.shape,
              input_sha256=hashlib.sha256(buf).hexdigest(),audit_errors=0,audit_fixes=0,
              layers={k:Counter(e['type'] for e in v) for k,v in layers.items()})
    (out/'geometry.json').write_text(A.js(dict(layers=layers,analysis=log)),encoding='utf8')
    (out/'summary.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':main()
