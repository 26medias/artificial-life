"""Replicate the endpoint contrasts with paired replacements on fresh worlds."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.experiments.collective import SEEDS, read
from alife.experiments.group_mixture import durations, mixed_simulation
from alife.experiments.group_tests import Test


def endpoints(root, cfg, seed, filtering, device="cpu", pressure="direct"):
    arena, design, v = read(root / f"{pressure}-intact-{seed}.json")
    other, check, b = read(root / f"{pressure}-{filtering}-{seed}.json")
    if arena != other or design != check or arena.count < 2:
        raise ValueError("Need matched cohorts with at least two individuals")

    def arm(n):
        sim = mixed_simulation(
            arena, v.to(device), b.to(device), n, design.hidden, filtering
        )
        return durations(sim, cfg)

    def replaced(n):
        m0, y0 = arm(n)
        m1, y1 = arm(n + 1)
        changed = m0 != m1
        if not (changed.sum(1) == 1).all() or not m1[changed].all():
            raise ValueError("Expected one newly peer-visible subject in each world")
        return y0[changed], y1[changed]

    rb, rv = replaced(0)
    cb, cv = replaced(arena.count - 1)
    paired = torch.stack((rb, rv, cb, cv), 1)
    return (paired * cfg.steps).round().int().cpu()


def summarize(records, steps):
    metrics = {}
    for mode in sorted({r["filter"] for r in records}):
        rows = [r["ticks"] for r in records if r["filter"] == mode]
        t = torch.as_tensor(rows, dtype=torch.float64) / steps
        if t.shape[-1] != 4 or t.shape[1] < 2 or t.min() < 0 or t.max() > 1:
            raise ValueError("Invalid endpoint data")
        metrics[mode] = {}
        for label, i in (("rare", 0), ("common", 2)):
            diff = t[:, :, i + 1] - t[:, :, i]
            # Every fit sees the same draws. Preserve this block when estimating
            # world sampling error conditional on the chosen policies.
            per_world = diff.mean(0)
            fits = diff.mean(1)
            metrics[mode][label] = {
                "blind": t[:, :, i].mean().item(),
                "visible": t[:, :, i + 1].mean().item(),
                "difference": per_world.mean().item(),
                "world_se": (per_world.std() / math.sqrt(per_world.numel())).item(),
                "per_fit": fits.tolist(),
            }
    return metrics


def study(root, device, cfg, batches=8, seeds=SEEDS):
    if batches < 1:
        raise ValueError("Need at least one batch")
    tests = [replace(cfg, seed=cfg.seed + b) for b in range(batches)]
    records = []
    for seed in seeds:
        for filtering in ("transparent", "occluded"):
            runs = [endpoints(root, c, seed, filtering, device) for c in tests]
            ticks = torch.cat(runs, 0)
            records.append({"seed": seed, "filter": filtering, "ticks": ticks.tolist()})
            print(seed, filtering, ticks.float().mean(0).tolist(), flush=True)
    return {
        "pressure": "direct",
        "tests": [asdict(c) for c in tests],
        "columns": ["rare_blind", "rare_visible", "common_blind", "common_visible"],
        "device": device,
        "torch": str(torch.__version__),
        "records": records,
        "metrics": summarize(records, cfg.steps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/collective"))
    parser.add_argument("--out", type=Path, default=Path("runs/group-rare.json.gz"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--batches", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = study(
        args.root, args.device, Test(seed=167347, worlds=args.worlds), args.batches
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as out:
        json.dump(results, out, allow_nan=False, separators=(",", ":"))
    print(json.dumps(results["metrics"], indent=2))
