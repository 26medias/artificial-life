"""Repeat training with new populations under visible and occluding peer surfaces."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.experiments import residents as r
from alife.experiments.archive import load, save

OPTICS = ("visible", "dark")
SEEDS = tuple(range(171101, 171125))
ROOT = Path("runs/specialization")


def start_actor(population_seed):
    if population_seed not in SEEDS:
        raise ValueError("Unknown population seed")
    return r.SEEDS[SEEDS.index(population_seed) % len(r.SEEDS)]


def schedule(seeds):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(SEEDS):
        raise ValueError("Use distinct population training seeds")
    return [(k, start_actor(k)) for k in seeds]


def read(
    root, population_seed, optic, *, source=r.c.ROOT, protocol=r.DEFAULT, device="cpu"
):
    if optic not in OPTICS:
        raise ValueError("Unknown optical condition")
    original = start_actor(population_seed)
    data = load(root / f"{optic}-{population_seed}.json.gz")
    return r.validate(
        data, original, optic, protocol, source=source, population_seed=population_seed
    ).to(device)


def study(
    out,
    *,
    seeds=SEEDS,
    source=r.c.ROOT,
    device="cpu",
    graph=False,
    resume=False,
    audit=False,
    protocol=r.DEFAULT,
):
    for seed, original in schedule(seeds):
        for optic in OPTICS:
            path = out / f"{optic}-{seed}.json.gz"
            if audit or (resume and path.exists()):
                read(out, seed, optic, source=source, protocol=protocol)
                continue
            print("population", seed, "start", original, optic, flush=True)
            data = r.train(
                original,
                optic,
                device,
                protocol=protocol,
                graph=graph,
                source=source,
                population_seed=seed,
            )
            r.validate(
                data, original, optic, protocol, source=source, population_seed=seed
            )
            save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=r.c.ROOT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
