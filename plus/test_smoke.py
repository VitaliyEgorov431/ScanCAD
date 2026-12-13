"""Exercise the CLI without downloads, model weights, CAD software or private scans."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ezdxf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from fixtures import build


class ScanCADTest(unittest.TestCase):
    def test_geometry(self):
        with tempfile.TemporaryDirectory() as work:
            src = Path(work) / "plan.png"
            out = src.with_suffix(".dxf")
            build(501, "solid", 0, preview=src)
            cmd = [sys.executable, ROOT / "scan_plus.py", src, out, "--mode", "geometry", "--deskew"]
            subprocess.run(cmd, check=True, cwd=work)
            doc = ezdxf.readfile(out)
            self.assertFalse(doc.audit().has_errors)
            self.assertTrue(len(doc.modelspace().query('INSERT[layer=="WALL_MATERIAL"]')))
            for layer in ("ROOMS", "WINDOWS", "DOORS"):
                self.assertTrue(doc.layers.has_entry(layer))
            self.assertTrue(out.with_suffix(".aligned.png").exists())
            self.assertTrue(out.with_suffix(".alignment.json").exists())
            original = out.read_bytes()
            self.assertNotEqual(subprocess.run(cmd, cwd=work, capture_output=True).returncode, 0)
            self.assertEqual(original, out.read_bytes())


if __name__ == "__main__":
    unittest.main()
