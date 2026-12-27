"""Intervene on receptor placement and replenishment in the mosaic experiment."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments.adaptation import SEEDS
from alife.experiments.mosaic import LIFE, POLICIES, Testbed, study

PLACEMENTS = (0.0, 0.15, 0.30, 0.45, 0.50, 0.55, 0.60, 0.65, 0.75, 0.90, 1.0)
REGROWTH = (0.0, 0.025, 0.06, 0.12, 0.25, 1.0)


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    )
    pending.replace(path)


def sweep(name, root, worlds, device, path, *, seeds=SEEDS):
    measurements = []
    if name == "replenishment":
        levels = REGROWTH
    elif name == "placement":
        levels = PLACEMENTS
    else:
        raise ValueError("Unknown intervention")
    for level in levels:
        print(name, level, flush=True)
        if name == "replenishment":
            result = study(
                root,
                replace(LIFE, regrowth=level),
                worlds,
                device,
                seeds=seeds,
                routes=("hybrid", "reset"),
            )
        else:
            result = study(
                root,
                Testbed(),
                worlds,
                device,
                seeds=seeds,
                kinds=("inertia",),
                routes=("hybrid", "reset"),
                drift=level,
            )
        measurements.append({"value": level, "results": result})
        save(path, {"name": name, "levels": levels, "measurements": measurements})
    return measurements


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("intervention", choices=("placement", "replenishment"))
    p.add_argument("--policies", type=Path, default=POLICIES)
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    sweep(
        args.intervention,
        args.policies,
        args.worlds,
        args.device,
        args.out or Path(f"runs/{args.intervention}.json"),
        seeds=args.seeds,
    )
