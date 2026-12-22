"""Resolve release paths without reference to the original project or working directory."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
RELEASE = CODE.parent
REFERENCE = RELEASE / "reference"
ASSETS = RELEASE / "assets"
DATA = Path(os.environ.get("PAPER_DATA_ROOT", RELEASE.parent / "Data")).resolve()
OUTPUT = Path(os.environ.get("PAPER_OUTPUT_ROOT", RELEASE.parent / "output")).resolve()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def reference(name):
    """Filenames in reference/ are unique across the six data groups."""
    found = list(REFERENCE.rglob(name))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one reference table for {name}, got {len(found)}")
    return found[0]


def output(folder):
    base = (OUTPUT / folder).resolve()
    if any(base.is_relative_to(p) for p in (DATA, RELEASE)):
        raise ValueError("Choose an output directory outside Code and Data.")
    base.mkdir(parents=True, exist_ok=True)
    return base


def require_data():
    if not (DATA / "embeddings/index.parquet").is_file():
        raise FileNotFoundError(
            f"Missing supporting data in {DATA}. Extract Supporting_data.zip beside "
            "Code/ or use --data-root /path/to/Data before the subcommand."
        )


def choose_device(name):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Try --device cpu.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return name
