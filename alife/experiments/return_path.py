"""Select with a bidirectional path or allow only outward transmission."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.experiments.channels import GROUPS, check
from alife.experiments.origin import Design, evolve, export, read

SEEDS = (110201, 110221, 110237, 110261)
PATHS = ("return", "outward")


def validate(meta, group, path, seed):
    check(meta, group, "other", seed)
    if path not in PATHS or meta["return_path"] != (path == "return"):
        raise ValueError("Unexpected transmission direction")


def run(params, out, *, seeds=SEEDS, resume=False):
    start = monotonic()
    for seed in seeds:
        for group in GROUPS:
            for path in PATHS:
                filename = out / f"{group}-{path}-{seed}.json.gz"
                if resume and filename.exists():
                    _, info = read(filename)
                    validate(info, group, path, seed)
                    if info["design"] != asdict(params):
                        raise ValueError("Incompatible design")
                    continue
                print(seed, group, path, flush=True)
                genes, info = evolve(
                    params,
                    group,
                    seed,
                    sense_own=False,
                    transmission=True,
                    return_path=path == "return",
                    verbose=True,
                )
                validate(info, group, path, seed)
                export(filename, genes, info)
                print("Saved", filename, round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/return-path"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--resume", action="store_true")
    for param in ("worlds", "population", "generations"):
        p.add_argument("--" + param, type=int, default=getattr(Design, param))
    a = p.parse_args()
    torch.set_num_threads(2)
    run(
        Design(worlds=a.worlds, population=a.population, generations=a.generations),
        a.out,
        seeds=a.seeds,
        resume=a.resume,
    )
