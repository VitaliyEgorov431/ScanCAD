"""Candidate boundaries from intersections, shared faces and a bounded beam walk."""

import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, islice

import cv2
import networkx as nx
from geometry import lines, norm, np, pts, rot, typ, unit, uv, valid
from shapely import LineString, STRtree
from shapely.ops import polygonize, unary_union


def _init_worker(faces):
    # One immutable set per child, even on platforms without fork.
    global _worker_faces
    _worker_faces = faces


def _merge(faces, group):
    g = unary_union([faces[j] for j in group])
    if g.geom_type == "Polygon" and g.area / g.envelope.area > 0.35:
        return np.array(g.simplify(1.45).exterior.coords[:-1])
    return None


def _merge_job(group):
    return _merge(_worker_faces, group)


def merge_faces(faces, rag, workers=0):
    """Run independent GEOS unions in parallel; keep the original insertion order."""
    if workers < 0:
        raise ValueError("workers must be non-negative")
    if not workers:
        # On small drawings worker start-up dominates the unions.
        cores = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        workers = min(10, cores) if rag.number_of_edges() >= 512 else 1

    def jobs():
        for i in rag:
            js = sorted(rag[i], key=lambda j: -rag[i][j]["weight"])[:5]
            for j in js:
                if j > i:
                    yield [i, j]
            for k in range(2, len(js) + 1):
                yield [i] + js[:k]

    it = jobs()
    batch = list(islice(it, 1024))
    workers = min(workers, len(batch), 61)
    if workers <= 1:
        for group in chain(batch, it):
            yield _merge(faces, group)
        return
    # Avoid forking an initialized CUDA/OpenMP runtime.
    context = mp.get_context(
        "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(faces,),
    ) as pool:
        while batch:
            yield from pool.map(_merge_job, batch, chunksize=8)
            batch = list(islice(it, 1024))


def propose(im, P, workers=0):
    L, U = uv(P)
    dark = cv2.dilate(np.uint8(im < 212), np.ones((3, 3), np.uint8))
    edges0 = [LineString(x) for x in P]
    idx = STRtree(edges0)
    # retain parent primitives while splitting the plane
    network = unary_union(edges0)
    faces = [
        x for x in polygonize(network) if x.area > 45 and len(x.exterior.coords) < 75
    ]
    V = {}
    segs = []
    ad = defaultdict(list)

    def save(p, src, beam=0):
        p = np.asarray(p)
        if len(p) < 3 or len(p) > 18 or not valid(p):
            return
        key = tuple(np.round(np.r_[p.min(0), p.max(0), p.mean(0), len(p)], 1))
        if key in V:
            d = V[key]
            if src not in d["source"]:
                d["source"] += src
            if beam and not d["beam"]:
                d["beam"] = beam
            return
        V[key] = dict(raw=pts(p), source=src, beam=beam)

    def accepted_gap(a, b):
        z = np.linspace(a, b, 13).astype(int)
        return (
            dark[z[:, 1].clip(0, len(im) - 1), z[:, 0].clip(0, im.shape[1] - 1)].mean()
            > 0.9
        )

    for i in np.flatnonzero(L >= 8):
        for j in sorted(idx.query(edges0[i], predicate="dwithin", distance=9)):
            if i >= j or L[j] < 8:
                continue
            t = abs(U[i] @ U[j])
            w = rot(U[i])
            if t > 0.998:
                if abs((P[j] - P[i, 0]) @ w).max() > 1.3:
                    continue
                v = np.vstack([P[i], P[j]])
                k = np.argsort(v @ U[i])
                q = v[k]
                if norm(q[-1] - q[0]) < max(L[i], L[j]) + 4 or not accepted_gap(
                    q[1], q[2]
                ):
                    continue
                segs.append([int(i), int(j)])
                continue
            if t > 0.93:
                continue
            q = P[j, 0] + U[j] * ((P[i, 0] - P[j, 0]) @ w / (U[j] @ w))
            d1 = norm(P[i] - q)
            d2 = norm(P[j] - q)
            if max(d1.min(), d2.min()) > 10:
                continue
            for a, b, da, db in [(i, j, d1, d2), (j, i, d2, d1)]:
                ad[int(a), int(da.argmin())].append(
                    (
                        int(b),
                        int(db.argmin()),
                        q.tolist(),
                        float(da.min() + db.min() + 1.5 * t),
                    )
                )
    # C and D ordinary and collinear-bridged polygons
    for typ0, family in [
        ("C", faces),
        (
            "D",
            polygonize(
                unary_union(
                    edges0
                    + [
                        LineString(
                            P[[i, j]].reshape(-1, 2)[
                                np.argsort(P[[i, j]].reshape(-1, 2) @ U[i])
                            ][[0, -1]]
                        )
                        for i, j in segs
                    ]
                )
            ),
        ),
    ]:
        for p in family:
            if p.area > 90:
                save(np.array(p.simplify(1).exterior.coords[:-1]), typ0)
    # E shared boundary graph, connected unions up to six faces
    ft = STRtree(faces)
    rag = nx.Graph()
    for i, p in enumerate(faces):
        for j in ft.query(p, predicate="touches"):
            if j <= i:
                continue
            size = p.intersection(faces[j]).length
            if size < 5:
                continue
            rag.add_edge(i, int(j), weight=size)
    for boundary in merge_faces(faces, rag, workers):
        if boundary is not None:
            save(boundary, "E")
    # F beam search, directed transition between opposite ends of each supported span
    for k in ad:
        ad[k] = sorted(ad[k], key=lambda t: t[3])[:6]
    for i in np.flatnonzero(L >= 12):
        if not ad[i, 0] or not ad[i, 1]:
            continue
        stack = [(0.0, (int(i),), 1, [], 1)]
        for depth in range(11):
            fresh = []
            for cost, path, side, points, rank in stack:
                for j, s, q, pen in ad[path[-1], side]:
                    if j == i and s == 0 and len(path) >= 3:
                        save(points + [q], "F", rank)
                    elif j > i and j not in path and ad[j, 1 - s]:
                        fresh.append(
                            (cost + pen, path + (j,), 1 - s, points + [q], rank)
                        )
            stack = [
                (c, p, s, z, max(r, k + 1))
                for k, (c, p, s, z, r) in enumerate(
                    sorted(fresh, key=lambda a: a[0])[:100]
                )
            ]
            if not stack:
                break
    d = []
    for h in V.values():
        p = np.array(h["raw"])
        q = []
        members = []
        over = []
        for a, b in lines(p):
            u = unit(b - a)
            v = rot(u)
            l = norm(b - a)
            j = idx.query(LineString([a, b]), predicate="dwithin", distance=4)
            j = j[abs(U[j] @ u) > 0.975]
            x = P[j] - a
            t = np.sort(x @ u, axis=1)
            cov = np.diff(t.clip(0, l), axis=1)[:, 0]
            err = abs(x @ v).mean(1)
            mask = (cov > min(4, l * 0.45)) & (err < 3.7)
            if not mask.any():
                break
            rank = (
                cov / np.maximum(l, L[j]) * 1.5
                + cov / l
                - 0.13 * err
                - 8 * (1 - abs(U[j] @ u))
            )
            k = np.argmax(np.where(mask, rank, -100))
            v0 = j[k]
            members.append(int(v0))
            over.append(float(cov[k] / l))
            q.append(P[v0])
        if len(q) != len(p) or len(set(members)) < len(q):
            continue
        verts = []
        for (a, b), (x, y) in zip(q[-1:] + q[:-1], q):
            v = rot(y - x)
            den = (b - a) @ v
            if abs(den) < 1e-5:
                break
            verts.append(a + (b - a) * ((x - a) @ v / den))
        z = np.array(verts)
        if len(z) != len(p) or not valid(z) or max(norm(z - p)) > 9:
            continue
        h.update(fit=pts(z), members=members, kind=typ(z), coverage=round(min(over), 3))
        d.append(h)

    return d
