"""Portable, compressed, non-executable measurements and policy weights."""

import gzip
import json
from pathlib import Path

import torch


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


def encode(genes):
    """Repeated synapse values share a dictionary. Float32 bits round-trip."""
    result = {}
    for k, v in genes.items():
        values, idx = torch.unique(v.flatten(), return_inverse=True)
        result[k] = {
            "shape": list(v.shape),
            "values": values.tolist(),
            "indices": idx.tolist(),
        }
    return result


def decode(data):
    result = {}
    for name, table in data.items():
        index = torch.tensor(table["indices"], dtype=torch.long)
        values = torch.tensor(table["values"], dtype=torch.float32)
        if (
            not values.isfinite().all()
            or (index < 0).any()
            or (index >= len(values)).any()
        ):
            raise ValueError("Invalid weight archive")
        result[name] = values[index].view(*table["shape"])
    return result
