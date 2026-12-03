from pathlib import Path
O=B=Path('.')
import os,sys,json,time,hashlib,collections,xml.etree.ElementTree as ET
from pathlib import Path
import audit,replay,experiment,cv2,ezdxf,numpy as np,scipy
from audit import lines,mask,distance,interval
fields=dict(H='hospital',R='right',L='lower',P18='10624',P19='p19')
norm=lambda x:np.linalg.norm(x,axis=-1)
def js(x):return json.dumps(x,ensure_ascii=False,default=lambda v:v.tolist(),allow_nan=False)
def put(f,x):(O/f).write_text(js(x),encoding='utf8')
def get(f):return json.loads(Path(f).read_text('utf8'))
def sha(x):return hashlib.sha256(x).hexdigest()
def png(f,x):cv2.imencode('.png',x)[1].tofile(O/f)
def svg(path):
 g=[e.get('id') for e in ET.parse(path).getroot()]
 return lines(path,g[0]),[(k,l.tolist()) for k in g[1:] for l in lines(path,k)]
flip=np.array([1,-1])
def stats(a):
 return [len(a),*np.percentile(a,[50,95,100])] if len(a) else [0,None,None,None]


