"""Synthetic tests without project drawings or mandatory model downloads."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ezdxf
from export_text import signature
from models import DEFAULT
from PIL import Image, ImageDraw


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
