"""Download the three public v7.1 checkpoints and verify their SHA-256."""
import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "https://github.com/VitaliyEgorov431/ScanCAD/releases/download/v7.1/"
WEIGHTS = {}
for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    digest, filename = line.split()
    if filename not in {"mask.pth", "cubi.pkl", "fit-real.pt"}:
        raise ValueError(filename)
    WEIGHTS[filename] = digest


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}. Move this file aside before retrying.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing files offline")
    args = parser.parse_args()
    folder = ROOT / "weights"
    folder.mkdir(exist_ok=True)
    for name, expected in WEIGHTS.items():
        path = folder / name
        if path.exists() or args.check:
            verify(path, expected)
        else:
            print(f"Downloading {name}...", flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                part = Path(temp) / name
                with urllib.request.urlopen(BASE + name, timeout=120) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                verify(part, expected)
                part.replace(path)
        print(f"OK  {name}")


if __name__ == "__main__":
    main()
