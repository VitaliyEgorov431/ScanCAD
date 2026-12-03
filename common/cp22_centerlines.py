"""Fit CAD primitives to centerline paths in the lower-left quarter of the hotel sheet."""
from collections import Counter
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from skimage.morphology import skeletonize

from cp17_wall_pilot import CROPS, score


def paths(skeleton):
    padded = np.pad(skeleton, 1)
    w = padded.shape[1]
    pixels = set(np.flatnonzero(padded).tolist())
    graph = {}
    for i in pixels:
        neighbors = [i + k for k in (-w, w, -1, 1) if i + k in pixels]
        for dy in (-w, w):
            for dx in (-1, 1):
                if i + dy + dx in pixels and i + dy not in pixels and i + dx not in pixels:
                    neighbors.append(i + dy + dx)
        graph[i] = set(neighbors)
    ends = {i for i in graph if len(graph[i]) != 2}
    for first in [*ends, *graph]:
        while graph[first]:
            chain = [first]
            cur = first
            while graph[cur]:
                nxt = graph[cur].pop()
                graph[nxt].remove(cur)
                chain.append(nxt)
                cur = nxt
                if cur in ends or cur == first:
                    break
            if len(chain) >= 5:
                y, x = np.divmod(chain, w)
                yield np.column_stack((x-1, y-1)).astype(float)


def fit(points, model):
    a, b = points[[0, -1]]
    chord = b - a
    length = np.linalg.norm(chord)
    offsets = points - a
    error = np.abs(offsets @ chord[::-1].__mul__([-1, 1])) / max(length, 1)
    if length >= 3 and error.max() <= 1.7:
        model.add_line(a * [1,-1], b * [1,-1])
        return
    if len(points) >= 12:
        center0 = points.mean(axis=0)
        q = points - center0
        cx, cy, _ = np.linalg.lstsq(np.column_stack((2*q, np.ones(len(q)))),
                                     (q*q).sum(axis=1), rcond=None)[0]
        center = center0 + [cx, cy]
        v = points - center
        radii = np.linalg.norm(v, axis=1)
        r = radii.mean()
        angles = np.unwrap(np.arctan2(-v[:,1], v[:,0]))
        sweep = angles[-1] - angles[0]
        if (r >= 4 and abs(sweep) >= 0.45 and np.max(np.abs(radii-r)) <= 1.6
                and np.abs(np.diff(angles)).sum() <= abs(sweep)*1.12):
            if length == 0:
                model.add_circle(center*[1,-1], r)
            else:
                start, end = np.degrees(angles[[0,-1]])
                if sweep < 0:
                    start, end = end, start
                model.add_arc(center*[1,-1], r, start, end)
            return
    if len(points) >= 8:
        cut = int(np.clip(error.argmax(), 3, len(points)-4)) if length else len(points)//2
        fit(points[:cut+1], model)
        fit(points[cut:], model)
    elif length >= 3:
        model.add_line(a*[1,-1], b*[1,-1])


def main():
    out = Path("output/cp22-lower-left")
    out.mkdir(exist_ok=True)
    import pymupdf
    with pymupdf.open("output/cp16-hotel/source.pdf") as pdf:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.Pixmap(pdf, pdf[0].get_images()[0][0]))
        top = pix.height//2
        gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height,pix.width)[top:, :pix.width//2].copy()
    cv2.imwrite(str(out/"source.png"), gray)
    doc = ezdxf.new("R2010")
    doc.units = 0
    for chain in paths(skeletonize(gray < 128)):
        fit(chain, doc.modelspace())
    h,w = gray.shape
    doc.set_modelspace_vport(height=h*1.1, center=(w/2,-h/2))
    doc.saveas(out/"centerlines.dxf")
    check = ezdxf.readfile(out/"centerlines.dxf")
    audit = check.audit()
    assert not audit.errors and not audit.fixes
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    lines = []
    for e in check.modelspace():
        if e.dxftype() == "LINE":
            pts = np.array([e.dxf.start,e.dxf.end])[:,:2]*[1,-1]
            lines.append(pts)
        else:
            pts = np.array(list(e.flattening(0.2)))[:,:2]*[1,-1]
        cv2.polylines(overlay,[np.rint(pts).astype("int32")],False,(220,80,0),2)
    cv2.imwrite(str(out/"overlay.png"),overlay)
    (x,y,xx,yy), refs = CROPS["corner"]
    cv2.imwrite(str(out/"corner.png"),overlay[y-top:yy-top,x:xx])
    matches = score(np.array(lines), np.array(refs).reshape(-1,2,2)-[0,top])
    print(gray.shape,Counter(e.dxftype() for e in check.modelspace()),matches)


if __name__ == "__main__":
    main()
