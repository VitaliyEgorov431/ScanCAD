"""Create editable blocks; verify the positions after a move in memory."""

import json

import ezdxf
import networkx as nx
from geometry import Polygon, np, pts


def group(dest, Y):
    def xy(c):
        return np.array([c[0], Y - c[1]])

    doc = ezdxf.readfile(dest / "contours.dxf")
    ms = doc.modelspace()

    def pts2(e):
        if e.dxftype() == "LINE":
            return np.array([xy(e.dxf.start), xy(e.dxf.end)])
        if e.dxftype() == "LWPOLYLINE":
            return np.array([xy(x) for x in e.get_points("xy")])
        if e.dxftype() == "CIRCLE":
            return xy(e.dxf.center) + np.array([[1, 1], [-1, -1]]) * e.dxf.radius

    entities = {
        e.dxf.handle: pts2(e)
        for e in ms
        if e.dxftype() in ["LINE", "LWPOLYLINE", "CIRCLE"]
        and len(pts2(e)) > 0
        and not doc.layers.get(e.dxf.layer).is_off()
    }
    ps = {
        e.dxf.handle: Polygon(entities[e.dxf.handle])
        for e in ms.query("LWPOLYLINE")
        if e.closed
        and 3 <= len(e) <= 14
        and not doc.layers.get(e.dxf.layer).is_off()
        and 12 < np.ptp(entities[e.dxf.handle], axis=0).max() < 430
    }
    G = nx.Graph()
    for i, p in ps.items():
        for j, q in ps.items():
            if i >= j:
                continue
            r = min(p.area, q.area) ** 0.5
            if p.distance(q) < r * 0.38 and min(p.area, q.area) > 0.12 * max(
                p.area, q.area
            ):
                G.add_edge(i, j)
    clusters = []
    busy = set()
    for k, group in enumerate(
        sorted(nx.connected_components(G), key=lambda c: sorted(c))
    ):
        seeds = sorted(group)
        bounds = np.vstack([entities[j] for j in seeds])
        w = np.ptp(bounds, axis=0)
        pad = 0.26 * w.max()
        a = bounds.min(0) - pad
        b = bounds.max(0) + pad
        children = [
            i
            for i, x in entities.items()
            if (x.min(0) >= a).all()
            and (x.max(0) <= b).all()
            and i not in busy
            and (i not in ps or i in group)
        ]
        if len(children) < 2 or busy.intersection(group):
            continue
        origin = xy(a)
        block = doc.blocks.new("C02_GROUP_%02d" % k)
        for i in children:
            e = doc.entitydb[i]
            c = e.copy()
            c.translate(-origin[0], -origin[1], 0)
            block.add_entity(c)
            ms.delete_entity(e)
        ref = ms.add_blockref(block.name, origin)
        busy.update(children)
        clusters.append(
            dict(
                name=block.name,
                handle=ref.dxf.handle,
                seeds=seeds,
                children=children,
                box=pts(np.array([a, b])),
            )
        )
    doc.saveas(dest / "groups.dxf")
    d = ezdxf.readfile(dest / "groups.dxf")
    a = d.audit()
    if a.errors or a.fixes:
        raise ValueError("Invalid block export")
    for g in clusters:
        ref = d.entitydb[g["handle"]]
        for shift in [0, 20]:
            ref.translate(shift, 0, 0)
            v = list(ref.virtual_entities())
            if len(v) != len(g["children"]):
                raise ValueError("Group size changed")
            for e, i in zip(v, g["children"]):
                if not np.allclose(
                    pts2(e), entities[i] + [shift, 0], atol=0.00001, rtol=0
                ):
                    raise ValueError("Block transform mismatch")
    (dest / "groups.json").write_text(json.dumps(clusters), encoding="utf8")

    return clusters
