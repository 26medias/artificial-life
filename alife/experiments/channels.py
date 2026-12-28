"""Factorial selection on access to personal and neighboring traces."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.experiments.origin import Design, evolve, export, read

SEEDS = (103001, 103007, 103019, 103043)
PATHS = {
    "both": (True, True),
    "own": (True, False),
    "other": (False, True),
    "neither": (False, False),
}
GROUPS = ("mixed", "siblings")


def check(metadata, group, paths, seed):
    if (
        metadata["arm"],
        metadata["seed"],
        metadata["sense_own"],
        metadata["transmission"],
    ) != (group, seed, *PATHS[paths]):
        raise ValueError("Run did not have the requested pathways")


def run(params, out, *, seeds=SEEDS, groups=GROUPS, cases=tuple(PATHS), resume=False):
    start = monotonic()
    for seed in seeds:
        for group in groups:
            for path in cases:
                own, other = PATHS[path]
                filename = out / f"{group}-{path}-{seed}.json.gz"
                if resume and filename.exists():
                    _, meta = read(filename)
                    check(meta, group, path, seed)
                    if meta["design"] != asdict(params):
                        raise ValueError("Incompatible experiment")
                    continue
                print("Pathways", group, path, seed, flush=True)
                genes, report = evolve(
                    params, group, seed, verbose=True, sense_own=own, transmission=other
                )
                check(report, group, path, seed)
                export(filename, genes, report)
                print(
                    "Saved",
                    filename,
                    "elapsed",
                    round(monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/channels"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--paths", nargs="+", choices=PATHS, default=list(PATHS))
    p.add_argument("--generations", type=int, default=Design.generations)
    p.add_argument("--worlds", type=int, default=Design.worlds)
    p.add_argument("--population", type=int, default=Design.population)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    run(
        Design(generations=a.generations, worlds=a.worlds, population=a.population),
        a.out,
        seeds=a.seeds,
        groups=a.groups,
        cases=a.paths,
        resume=a.resume,
    )
