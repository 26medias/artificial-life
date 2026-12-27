"""Test random and assortative group formation using measured survival payoffs."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

from alife.experiments.collective import PRESSURES, SEEDS, read
from alife.experiments.group_mixture import durations, mixed_simulation
from alife.experiments.group_tests import Test


def expected(frequency, visible, blind, *, assortment=0.0):
    """Mean survival weight of either phenotype given binomial group mates.

    visible[k] and blind[k] are payoffs with k visible peers, excluding self.
    A fraction of complete groups are clonal with matching population mix.
    """
    if len(visible) != len(blind) or len(visible) < 2:
        raise ValueError("Need one pair of payoffs per possible peer count")
    if not 0 <= frequency <= 1 or not 0 <= assortment <= 1:
        raise ValueError("Frequency and assortment must be in [0,1]")
    n = len(visible) - 1
    p = frequency
    probabilities = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]

    def average(payoff, clonal):
        mixed = sum(a * b for a, b in zip(payoff, probabilities, strict=True))
        return (1 - assortment) * mixed + assortment * clonal

    return average(visible, visible[-1]), average(blind, blind[0])


def successor(frequency, visible, blind, *, assortment=0.0):
    """Expected next frequency under inheritance proportional to living time."""
    a, b = expected(frequency, visible, blind, assortment=assortment)
    total = frequency * a + (1 - frequency) * b
    if total <= 0:
        raise ValueError("No survival weight available")
    return frequency * a / total


def assay(root, device, cfg, seed, label, filtering):
    arena, search, v = read(root / f"{label}-intact-{seed}.json")
    other, spec, b = read(root / f"{label}-{filtering}-{seed}.json")
    if arena != other or search != spec:
        raise ValueError("The policies must use the same arena and search budget")
    v, b = v.to(device), b.to(device)
    visible = []
    blind = []
    paired = []
    individual = []
    previous = old = None
    for n in range(arena.count + 1):
        sim = mixed_simulation(arena, v, b, n, search.hidden, filtering)
        full, values = durations(sim, cfg)
        full, values = full.cpu(), values.cpu()
        if n < arena.count:
            blind.append((values * (~full)).sum(1) / (arena.count - n))
        if previous is not None:
            visible.append((values * full).sum(1) / n)
            changed = full != previous
            if not (changed.sum(1) == 1).all():
                raise RuntimeError("Paired worlds must differ by one focal type")
            individual.append((values - old)[changed])
            paired.append(visible[-1] - blind[n - 1])
        previous, old = full, values
    a, b = [torch.stack(x).mean(1).tolist() for x in (visible, blind)]
    focal = torch.stack(individual)
    diff = torch.stack(paired)
    return {
        "pressure": label,
        "filter": filtering,
        "seed": seed,
        "visible": a,
        "blind": b,
        "difference": diff.mean(1).tolist(),
        "paired_se": (diff.std(1) / math.sqrt(cfg.worlds)).tolist(),
        "focal_difference": focal.mean(1).tolist(),
        "focal_se": (focal.std(1) / math.sqrt(cfg.worlds)).tolist(),
        "clonal_gap": a[-1] - b[0],
    }


def study(root, device, cfg, seeds=SEEDS):
    records = []
    for seed in seeds:
        for label in PRESSURES:
            for filtering in ["transparent", "occluded"]:
                r = assay(root, device, cfg, seed, label, filtering)
                records.append(r)
                print(
                    seed,
                    label,
                    filtering,
                    "rare",
                    round(r["difference"][0], 4),
                    "common",
                    round(r["difference"][-1], 4),
                    "clonal",
                    round(r["clonal_gap"], 4),
                    flush=True,
                )
    return {
        "test": asdict(cfg),
        "device": device,
        "torch": str(torch.__version__),
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/collective"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--worlds", type=int, default=384)
    p.add_argument("--out", type=Path, default=Path("runs/group-frequency.json"))
    args = p.parse_args()
    torch.set_num_threads(2)
    result = study(
        args.root, args.device, Test(seed=138493, worlds=args.worlds), args.seeds
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
