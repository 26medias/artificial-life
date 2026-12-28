"""Portable, compressed, non-executable measurements and policy weights."""

import gzip
import json
from pathlib import Path


def save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if path.suffix == ".gz":
        text = gzip.compress(text, mtime=0)
    pending = path.with_suffix(".pending")
    pending.write_bytes(text)
    pending.replace(path)


def load(path: Path):
    text = path.read_bytes()
    if path.suffix == ".gz":
        text = gzip.decompress(text)
    return json.loads(text)
