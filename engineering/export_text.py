"""Layered TEXT-04 export. Re-read all outputs and check geometry."""

import hashlib
import json
import math
from collections import Counter

import ezdxf
import ezdxf.zoom
import numpy as np
from ezdxf.enums import TextEntityAlignment
from ocr import font, oriented


def check(doc):
    audit = doc.audit()
    if audit.errors or audit.fixes:
        raise ValueError("DXF audit detected errors or repairs")


def signature(d):
    from ezdxf.lldxf.tagwriter import TagCollector

    return [
        (
            b.name,
            [
                (e.dxf.handle, TagCollector.dxftags(e))
                for e in b
                if e.dxftype() != "TEXT"
            ],
        )
        for b in d.blocks
    ]


def libre(d):
    name = "lc_opengost-br"
    if name not in d.styles:
        d.styles.new(name, dxfattribs={"font": name + ".lff"})
    for e in d.modelspace().query("TEXT"):
        e.dxf.style = name
    return name


def attributes(a, y0):
    p = oriented(a)
    v = p[1] - p[0]
    w = np.linalg.norm(v)
    h = np.linalg.norm(p[2] - p[1])
    angle = math.degrees(math.atan2(-v[1], v[0])) % 360
    if abs(angle - round(angle / 90) * 90) < 0.8:
        angle = float(round(angle / 90) * 90 % 360)
    s = a["s"]
    name = a.get("font", "DejaVuSans")
    style = {
        "DejaVuSans": "T04_Arial",
        "DejaVuSerif": "T04_Times",
        "DejaVuSansCondensed": "T04_Narrow",
    }.get(name, "T04_Arial")
    height = max(1.0, h * 0.69)
    width = float(
        np.clip(
            w
            * 0.89
            * 26
            / (
                max((font(name).getlength(s) if font(name) else 21 * len(s)), 3)
                * height
            ),
            0.35,
            2.1,
        )
    )
    c = p.mean(0)
    return dict(
        style=style,
        height=float(height),
        width=width,
        angle=angle,
        center=[float(c[0]), float(y0 - c[1])],
    )


def layer(a):
    return "TEXT_" + (
        {"REVIEW": "REVIEW", "CONFLICT": "CONFLICT"}.get(a["deliver"], a["category"])
    )


def add(d, arr, mode):
    for name, file in [
        ("T04_Arial", "arial.ttf"),
        ("T04_Times", "times.ttf"),
        ("T04_Narrow", "arial.ttf"),
    ]:
        if name not in d.styles:
            d.styles.new(name, dxfattribs={"font": file})
    for l in [
        "MAIN",
        "LEVELS",
        "LABELS",
        "STAMP",
        "DIMENSIONS",
        "TABLES",
        "REVIEW",
        "CONFLICT",
    ]:
        k = d.layers.new(
            "TEXT_" + l,
            dxfattribs={"color": 30 if l == "REVIEW" else 1 if l == "CONFLICT" else 3},
        )
        if l == "CONFLICT" or (mode == "FINAL" and l == "REVIEW"):
            k.off()
    for a in arr:
        o = a["cad"]
        e = d.modelspace().add_text(
            a["s"],
            dxfattribs=dict(
                layer=layer(a),
                style=o["style"],
                height=o["height"],
                rotation=o["angle"],
                width=o["width"],
            ),
        )
        e.set_placement(o["center"], align=TextEntityAlignment.MIDDLE_CENTER)
        a[mode] = e.dxf.handle


def export(geom, dest, arr, y0, raster_hash):
    pure = ezdxf.readfile(geom)
    check(pure)
    if any(e.dxftype() in ("TEXT", "MTEXT") for e in pure.modelspace()):
        raise ValueError(
            "Expected text-free geometry. Use GEOMETRY.dxf or --librecad-only."
        )
    before = signature(pure)
    for i, a in enumerate(arr):
        if not a["s"].strip() or any(c in a["s"] for c in "\n\r\x00"):
            raise ValueError("Expected non-empty single-line TEXT")
        if a.get("raster_hash", raster_hash) != raster_hash:
            raise ValueError("Registry is for another raster")
        a["raster_hash"] = raster_hash
        a.setdefault("id", f"T04-{i + 1:06d}")
        a.setdefault("deliver", a.get("status", "REVIEW"))
        if a["deliver"] not in ["ACCEPT", "REVIEW", "CONFLICT"]:
            raise ValueError("Unknown delivery status")
        a.setdefault("category", "MAIN")
        a["layer"] = layer(a)
        if "cad" not in a:
            a["cad"] = attributes(a, y0)
    if len({a["id"] for a in arr}) != len(arr):
        raise ValueError("Duplicate text id")
    for mode in ["TEXT", "REVIEW", "FINAL"]:
        d = ezdxf.new("R2010") if mode == "TEXT" else ezdxf.readfile(geom)
        d.units = pure.units
        add(d, arr, mode)
        if mode == "TEXT" and arr:
            ezdxf.zoom.extents(d.modelspace())
        for compatible in [False, True]:
            name = mode + ("-LibreCAD" if compatible else "") + ".dxf"
            if compatible:
                libre(d)
            d.saveas(dest / name)
            doc = ezdxf.readfile(dest / name)
            check(doc)
            if mode != "TEXT" and signature(doc) != before:
                raise ValueError("Geometry changed in " + name)
            if len(doc.modelspace().query("TEXT")) != len(arr):
                raise ValueError("Text count mismatch")
            for a in arr:
                e = doc.entitydb[a[mode]]
                c = a["cad"]
                if (
                    e.dxf.text != a["s"]
                    or e.dxf.layer != a["layer"]
                    or e.dxf.style != ("lc_opengost-br" if compatible else c["style"])
                    or doc.layers.get(e.dxf.layer).is_off()
                    != (
                        a["deliver"] == "CONFLICT"
                        or mode == "FINAL"
                        and a["deliver"] == "REVIEW"
                    )
                    or not np.allclose(
                        [
                            e.dxf.height,
                            e.dxf.width,
                            e.dxf.rotation,
                            e.dxf.align_point.x,
                            e.dxf.align_point.y,
                        ],
                        [c["height"], c["width"], c["angle"], *c["center"]],
                        rtol=0,
                        atol=1e-6,
                    )
                ):
                    raise ValueError("Text mismatch " + a["id"])
    (dest / "TEXT.jsonl").write_text(
        "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in arr), encoding="utf8"
    )
    (dest / "audit.json").write_text(
        json.dumps(
            dict(
                version="8.0.1",
                geometry_sha256=hashlib.sha256(geom.read_bytes()).hexdigest(),
                raster_sha256=raster_hash,
                texts=len(arr),
                layers=Counter(r["layer"] for r in arr),
            ),
            indent=2,
        ),
        encoding="utf8",
    )
