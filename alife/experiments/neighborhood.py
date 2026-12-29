"""Fit the same optical writer with and without local spatial context."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments import witness as w

OUT = Path("runs/neighborhood/policies")
POLICIES = Path("results/neighborhood/policies")
SEEDS = tuple(range(247101, 247113))
RADII = {"point": 0, "local": 4}
SCENE = replace(w.DEFAULT, lateral=0.22)
FIT = w.learn.PAIRED


def read(root, seed, *, fit=FIT):
    return {
        name: w.read(seed, policies=root / name, scene=SCENE, fit=fit, radius=radius)
        for name, radius in RADII.items()
    }


def study(out=OUT, *, seeds=SEEDS, fit=FIT, **options):
    if not seeds or len(seeds) != len(set(seeds)) or set(seeds) - set(SEEDS):
        raise ValueError("Choose distinct observer fits")
    for seed in seeds:
        for name, radius in RADII.items():
            w.study(
                out / name,
                seeds=[seed],
                registry=SEEDS,
                scene=SCENE,
                fit=fit,
                radius=radius,
                **options,
            )
        print("verified both", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true")
    group = parser.add_mutually_exclusive_group()
    for flag in ("audit", "resume", "reproduce"):
        group.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
