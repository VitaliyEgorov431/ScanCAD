"""Synthetic tests without project drawings or mandatory model downloads."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ezdxf
import networkx as nx
import numpy as np
from contours import reconstruct
from export_text import signature
from models import DEFAULT
from PIL import Image, ImageDraw
from proposals import merge_faces, propose
from shapely import box


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.png = self.root / "лист.png"
        img = Image.new("L", (512, 280), 255)
        draw = ImageDraw.Draw(img)
        for x in [20, 167]:
            draw.rectangle([x, 35, x + 126, 153], outline=0, width=2)
        draw.text((45, 210), "SCAN 14700", fill=0, font_size=32)
        img.save(self.png)
        self.reg = self.root / "strings.jsonl"
        rows = [
            dict(
                s=s,
                p=[[x, 182], [x + 100, 182], [x + 100, 201], [x, 201]],
                status=status,
            )
            for x, s, status in [
                (20, "Ось № 12", "ACCEPT"),
                (156, "−0,25", "REVIEW"),
                (280, "О", "CONFLICT"),
            ]
        ]
        self.reg.write_text(
            "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in rows),
            encoding="utf8",
        )

    def cli(self, src, dst, *args):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("scan8.py")),
                str(src),
                str(dst),
                *map(str, args),
            ],
            check=True,
        )

    def test_assembly(self):
        out = self.root / "out"
        self.cli(self.png, out, "--registry", self.reg)
        base = ezdxf.readfile(out / "GEOMETRY.dxf")
        self.assertGreater(len(base.modelspace()), 0)
        for name, count in [("FINAL", 1), ("REVIEW", 2), ("TEXT", 2)]:
            d = ezdxf.readfile(out / (name + "-LibreCAD.dxf"))
            if name != "TEXT":
                self.assertEqual(signature(d), signature(base))
            text = d.modelspace().query("TEXT")
            self.assertEqual([e.dxf.text for e in text], ["Ось № 12", "−0,25", "О"])
            self.assertTrue(all(e.dxf.style == "lc_opengost-br" for e in text))
            self.assertEqual(
                sum(not d.layers.get(e.dxf.layer).is_off() for e in text), count
            )
        copy = self.root / "converted.dxf"
        self.cli(out / "REVIEW.dxf", copy, "--librecad-only")
        self.assertEqual(signature(ezdxf.readfile(copy)), signature(base))
        other = self.root / "again"
        self.cli(
            self.png,
            other,
            "--geometry",
            out / "GEOMETRY.dxf",
            "--registry",
            out / "TEXT.jsonl",
        )
        self.assertEqual(
            (other / "GEOMETRY.dxf").read_bytes(), (out / "GEOMETRY.dxf").read_bytes()
        )
        self.assertEqual(
            len(ezdxf.readfile(other / "FINAL.dxf").modelspace().query("TEXT")), 3
        )

    def test_rejected_contour_keeps_source_lines(self):
        # A rounded candidate can end up exactly on the minimum side length.
        points = [[10, 10], [50, 10], [50, 15], [10, 15]]
        doc = ezdxf.new("R2010")
        for (x, y), (u, v) in zip(points, points[1:] + points[:1]):
            doc.modelspace().add_line((x, 64 - y), (u, 64 - v))
        seed = self.root / "lines.dxf"
        doc.saveas(seed)
        candidate = dict(fit=points, members=[0, 1, 2, 3], kind="rectangle", coverage=1)
        with patch("contours.propose", return_value=[candidate]):
            reconstruct(seed, np.zeros((64, 64), np.uint8), self.root, 64, "fast")
        self.assertEqual(candidate["rejected"], "no_valid_variant")
        self.assertNotIn("q", candidate)
        result = ezdxf.readfile(self.root / "contours.dxf")
        self.assertEqual(signature(doc), signature(result))

    def test_ordered_unions_across_batches(self):
        faces = [box(i, 0, i + 1, 1) for i in range(530)]
        graph = nx.path_graph(len(faces))
        nx.set_edge_attributes(graph, 1, "weight")

        def result(workers):
            return [p.tolist() for p in merge_faces(faces, graph, workers)]

        expected = result(1)
        self.assertGreater(len(expected), 1024)
        self.assertEqual(expected, result(4))
        self.assertEqual(expected, result(0))
        with self.assertRaises(ValueError):
            result(-1)

    def test_parallel_proposals(self):
        lines = [[[x, 10], [x, 70]] for x in (10, 30, 50, 70)]
        lines.extend([[[10, y], [70, y]] for y in (10, 40, 70)])
        image = np.zeros((80, 80), np.uint8)
        points = np.array(lines, float)
        serial = propose(image, points, 1)
        self.assertTrue(any("E" in item["source"] for item in serial))
        self.assertEqual(serial, propose(image, points, 3))

    def test_raster_to_parallel_contours(self):
        # Exercise the actual CLI: trace imports a Plus helper before the
        # Engineering workers deserialize their graph jobs.
        image = Image.new("L", (320, 220), 255)
        draw = ImageDraw.Draw(image)
        for x in range(10, 311, 50):
            draw.line((x, 5, x, 215), 0)
        for y in range(10, 211, 50):
            draw.line((5, y, 315, y), 0)
        image.save(self.png)
        serial, parallel = self.root / "serial", self.root / "parallel"
        for out, workers in [(serial, 1), (parallel, 2)]:
            self.cli(self.png, out, "--workers", workers, "--no-ocr")
        for name in ("candidates.json", "trace.json", "groups.json"):
            self.assertEqual(
                (serial / name).read_bytes(), (parallel / name).read_bytes()
            )
        candidates = json.loads((parallel / "candidates.json").read_text())
        self.assertTrue(any("E" in item["source"] for item in candidates))
        self.assertEqual(
            signature(ezdxf.readfile(serial / "GEOMETRY.dxf")),
            signature(ezdxf.readfile(parallel / "GEOMETRY.dxf")),
        )

    def test_grouped_seed(self):
        d = ezdxf.new("R2010")
        for x in (20, 167):
            d.modelspace().add_lwpolyline(
                [(x, 245), (x + 126, 245), (x + 126, 127), (x, 127)], close=True
            )
        seed = self.root / "base.dxf"
        d.saveas(seed)
        out = self.root / "result"
        self.cli(self.png, out, "--seed", seed, "--no-ocr")
        self.assertEqual(
            len(ezdxf.readfile(out / "GEOMETRY.dxf").modelspace().query("INSERT")), 1
        )

    @unittest.skipUnless(
        (DEFAULT / "rec.onnx").exists(), "run models.py for OCR integration test"
    )
    def test_ocr(self):
        out = self.root / "inference"
        self.cli(self.png, out, "--scales", "1")
        self.assertGreater(
            len(ezdxf.readfile(out / "TEXT.dxf").modelspace().query("TEXT")), 0
        )


if __name__ == "__main__":
    unittest.main()
