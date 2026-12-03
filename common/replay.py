import numpy as np
import cv2
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
from pipeline import maps, save, read, render, mask, distance
from experiment import load, car_maps, labels
from vectorize import vectorize
from cubicasa_register import matrix
import solid


def cache(out, hints):
    np.savez_compressed(
        out / "hints.npz", **dict(zip(("early", "final", "classes"), hints))
    )


def extra():
    from vectorize import strokes

    gray = read("inputs/scan.png")
    out = Path("results/hospital")
    stage = Path("inputs/preprocess")
    hints = maps(
        *(
            np.load(stage / k / "hospital.npy")
            for k in ["boundary_pred", "refined_heuristic"]
        ),
        gray.shape,
    )
    cache(out, hints)
    cv2.imwrite(str(out / "scan.png"), gray)
    strokes(gray, out)
    solid.run(gray, out)
    gray = read("car.png")
    hints = car_maps(gray.shape)
    ref = load("reference.json")
    for wing in ["lower", "right"]:
        out = Path("results") / wing
        rr = ref[wing]
        x, y = rr["origin"]
        w, h = rr["size"]
        crop = np.s_[y - 256 : y + h + 256, x - 256 : x + w + 256]
        cache(out, [m[crop] for m in hints])
        save(out / "manual.json", [(k, [a + 256 for a in b]) for k, b in labels(rr)])
        strokes(gray[crop], out)
    out = Path("results/Carcur")
    out.mkdir(exist_ok=True)
    roi = np.zeros_like(gray)
    cv2.fillPoly(
        roi, [4 * np.array(ref["page_1400"]["manual_main_polygon"], np.int32)], 1
    )
    gray[roi == 0] = 255
    cv2.imwrite(str(out / "scan.png"), gray)
    walls = solid.run(gray, out)["solid-auto"]
    render(out / "walls.svg", gray.shape, [("walls", "#123d56", walls)])
    print("Carcur", len(walls))


def gold(name, shape):
    root = ET.parse(name + ".svg").getroot()
    parents = {c: e for e in root.iter() for c in e}
    (floor,) = [
        e
        for e in root.iter()
        if {"Floorplan", "Floor-1"} <= set(e.get("class", "").split())
    ]
    wall = np.zeros(shape, "uint8")
    cut = np.zeros_like(wall)
    boxes = []
    for g in floor.iter():
        typ = g.get("id")
        e = g.find("{*}polygon")
        if typ not in ["Wall", "Door", "Window"] or e is None:
            continue
        pts = np.fromstring(e.get("points").replace(",", " "), sep=" ").reshape(-1, 2)
        m = np.eye(3)
        while e is not None:
            m = matrix(e) @ m
            e = parents.get(e)
        xy = np.rint((np.c_[pts, np.ones(len(pts))] @ m.T)[:, :2]).astype("int32")
        cv2.fillPoly(wall if typ == "Wall" else cut, [xy], 1)
        if typ != "Wall":
            boxes.append((typ.lower(), [*xy.min(0), *xy.max(0)]))
    assert wall.any()
    x, y, w, h = cv2.boundingRect(wall)
    roi = np.zeros(shape, bool)
    roi[max(0, y - 10) : y + h + 10, max(0, x - 10) : x + w + 10] = True
    wall[cut > 0] = 0
    return wall - cv2.erode(wall, np.ones((3, 3), "uint8")), roi, boxes


def transfer():
    stage = Path("blueprint/data/preprocess")
    for key, name in [("c", "10624"), ("p19", "p19")]:
        out = Path("results") / name
        out.mkdir(exist_ok=True)
        gray = read(key + ".png")
        hints = maps(
            *(
                np.load(stage / k / (key + ".npy"))
                for k in ["boundary_pred", "refined_heuristic"]
            ),
            gray.shape,
        )
        cache(out, hints)
        g, roi, boxes = gold(key, gray.shape)
        save(out / "manual.json", boxes)
        cv2.imwrite(str(out / "gold.png"), g * 255)
        cv2.imwrite(str(out / "scan.png"), gray)
        res, base = vectorize(gray, out, hints, 3, boxes)
        res["all-lines"] = base
        scores = {}
        for k in [*res, "blueprint-only"]:
            p = hints[1] if k == "blueprint-only" else mask(gray.shape, res[k])
            scores[k] = {}
            for tol in [3, 5]:
                recall = (distance(p)[roi & (g > 0)] <= tol).mean()
                off = int(((distance(g) > tol) & roi & (p > 0)).sum())
                total = int(p[roi].sum())
                scores[k][str(tol)] = dict(
                    coverage=round(100 * recall, 2),
                    off_px=off,
                    total_px=total,
                    precision=round(100 * (1 - off / total), 2) if total else None,
                )
        save(out / "scores.json", scores)
        print(key, {k: v["3"] for k, v in scores.items() if "auto" in k})


if __name__ == "__main__":
    {"extra": extra, "transfer": transfer}[sys.argv[1]]()
