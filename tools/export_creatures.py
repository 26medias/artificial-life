"""Export the inference path of the frozen buffered steering networks."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from alife.analysis.measurements import encode_floats
from alife.experiments import disposition as d
from alife.experiments.archive import load, save
from alife.spatial import circle

OUT = Path("docs/brains")


def parameters(brain):
    if (
        brain.mode != "buffered"
        or not brain.eye.spec.intensity
        or brain.book.penalty.any()
        or brain.book.rate != 1
        or brain.regulator.period != 1
    ):
        raise ValueError("Expected the buffered contact policy")
    # The host does not train. Drop the reconstruction, touch prediction
    # and critic readouts. Store each convolution in [output, tap, input] order.
    values = {}
    for name, p in brain.state_dict().items():
        if name.startswith(("eye.decoder.", "eye.skin.", "value.", "book.")):
            continue
        if p.ndim == 3:
            p = p.transpose(1, 2)
        values[name] = p
    values["basis"] = brain.basis
    values["rays"] = circle(brain.spec.rays)
    values["commands"] = torch.cat((torch.zeros(1, 2), circle(brain.spec.turns)))
    return {k: encode_floats(v.detach().cpu().contiguous()) for k, v in values.items()}


def build(policy, *, policies=d.n.POLICIES, root=d.n.r.ROOT):
    model = d.n.r.read(policies, "buffered", policy, root=root)
    files = [
        policies / f"buffered-{policy}.json.gz",
        root / f"history-{policy - 38000}.json.gz",
    ]
    return {
        "format": "artificial-life/vision/1",
        "seed": policy,
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "match": model.book.match,
        "scale": model.book.scale,
        "weights": parameters(model),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    for seed in d.SEEDS:
        path = args.out / f"{seed}.json"
        data = build(seed)
        if args.audit:
            if data != load(path):
                raise ValueError(f"{seed} differs from the training checkpoints")
        else:
            save(path, data)
        print(seed, path.stat().st_size)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
