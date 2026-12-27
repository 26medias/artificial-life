"""Train the same modular policy with different contact laws and receptor sets."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments.navigation import Fit, export, train
from alife.habitats.encounters import Passage

SEEDS = (601, 607, 613, 617, 619)
DEFAULT_FIT = Fit()
CALIBRATED = Passage(measure_speed=True, speed_zero=0.10, speed_scale=0.02)
DESIGNS = {
    "optical": Passage(motion_probability=1.0),
    "coupled": Passage(motion_probability=1.0, measure_speed=True),
    "calibrated": replace(CALIBRATED, motion_probability=1.0),
    "variable": replace(CALIBRATED, motion_probability=0.5),
    "material": CALIBRATED,
}


def study(
    out, device, *, seeds=SEEDS, designs=tuple(DESIGNS), fit=DEFAULT_FIT, graph=False
):
    for seed in seeds:
        for name in designs:
            cfg = DESIGNS[name]
            print("Receptor and environment condition", name, flush=True)
            model, info = train("hybrid", seed, cfg, fit, device, graph=graph)
            info["condition"] = name
            export(out / f"{name}-{seed}.json.gz", model, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/motion"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--designs", nargs="+", choices=DESIGNS, default=tuple(DESIGNS))
    p.add_argument("--worlds", type=int, default=Fit.worlds)
    p.add_argument("--batches", type=int, default=Fit.batches)
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.out,
        args.device,
        seeds=args.seeds,
        designs=args.designs,
        fit=Fit(worlds=args.worlds, batches=args.batches),
        graph=args.graph and args.device.startswith("cuda"),
    )
