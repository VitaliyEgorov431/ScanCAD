"""Download pinned PaddlePaddle OCR checkpoints; inference never downloads anything."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "weights"
DET = "PP-OCRv6_medium_det_onnx"
REC = "eslav_PP-OCRv5_mobile_rec_onnx"
FILES = {
    "det.onnx": (
        DET,
        "61323801669c338b7891481ec7bac61ce31b576a",
        "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1",
    ),
    "rec.onnx": (
        REC,
        "9a32171fc5718746875e1a261818884517975013",
        "b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd",
    ),
    "rec.yml": (
        REC,
        "9a32171fc5718746875e1a261818884517975013",
        "025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a",
    ),
}


def verify(path, sha):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run engineering/models.py first.")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Checksum failed: {path}")


def install(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, (model, rev, sha) in FILES.items():
        p = folder / name
        if not p.exists():
            url = f"https://huggingface.co/PaddlePaddle/{model}/resolve/{rev}/inference{p.suffix}"
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                tmp = Path(temp) / name
                with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                    shutil.copyfileobj(r, f)
                verify(tmp, sha)
                tmp.replace(p)
        verify(p, sha)
        print(name, "OK")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--models", type=Path, default=DEFAULT)
    install(a.parse_args().models)
