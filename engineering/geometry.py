"""Shared definitions for CONTOUR-02. Input coordinates are pixels, y up in DXF."""

import ezdxf
import numpy as np
from ezdxf.render.hatching import hatch_entity
from shapely import Polygon


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / max(1e-8, norm(x))


def rot(x):
    return np.array([-x[1], x[0]])


def uv(p):
    l = norm(p[:, 1] - p[:, 0])
    return l, (p[:, 1] - p[:, 0]) / np.maximum(l[:, None], 1e-8)


def xy(c, Y):
    return np.array([c[0], Y - c[1]])


def read_scene(file, Y):
    from ezdxf import path

    lines0 = []
    ids = []
    extra = []
    doc = ezdxf.readfile(file)

    def add(e, root):
        if doc.layers.get(e.dxf.layer).is_off():
            return
        t = e.dxftype()
        if t == "INSERT":
            for ent in e.virtual_entities():
                add(ent, False)
        elif t == "LINE" and root:
            if (e.dxf.end - e.dxf.start).magnitude > 1e-6:
                lines0.append([xy(e.dxf.start, Y), xy(e.dxf.end, Y)])
                ids.append(e.dxf.handle)
        elif t == "HATCH":
            extra.extend(
                [
                    [xy(a, Y), xy(b, Y)]
                    for a, b in hatch_entity(e, jiggle_origin=False)
                    if (a - b).magnitude > 0.1
                ]
            )
        elif t in (
            "LINE",
            "ARC",
            "CIRCLE",
            "LWPOLYLINE",
            "SPLINE",
            "POLYLINE",
            "ELLIPSE",
        ):
            p = np.array([xy(v, Y) for v in path.make_path(e).flattening(0.3)])
            if len(p) > 1:
                extra.extend(zip(p, p[1:]))

    for e in doc.modelspace():
        add(e, True)
    return np.array(lines0).reshape(-1, 2, 2), ids, np.array(extra).reshape(-1, 2, 2)


def lines(p):
    return np.stack([p, np.roll(p, -1, axis=0)], 1)


def valid(p):
    if not 3 <= len(p) <= 32:
        return False
    d = Polygon(p)
    return d.is_valid and d.area > 90 and min(norm(p - np.roll(p, 1, axis=0))) > 5


def angle(p):
    u = uv(lines(p))[1]
    return (u * np.roll(u, 1, axis=0)).sum(1)


def typ(p):
    if len(p) == 4:
        if abs(angle(p)).max() < 0.07:
            return "rectangle"
        u = uv(lines(p))[1]
        if max(abs(u[0] @ u[2]), abs(u[1] @ u[3])) > 0.998:
            return "trapezoid"
    return "polygon"


def pts(x):
    return np.round(x, 4).tolist()


def support(p, m):
    q = np.roll(p, -1, axis=0)
    z = p[:, None] + (q - p)[:, None] * np.linspace(0, 1, 61)[None, :, None]
    x, y = z.astype(int).transpose(2, 0, 1)
    return m[y.clip(0, m.shape[0] - 1), x.clip(0, m.shape[1] - 1)]
