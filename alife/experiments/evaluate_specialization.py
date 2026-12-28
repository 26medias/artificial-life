"""Cross test optics with training optics for repeated histories of the same actors."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import competition as c
from alife.experiments import evaluate_residents as ev
from alife.experiments import residents as r
from alife.experiments import specialization as s
from alife.experiments.archive import load, save

BOOT = 171151


def matches(brains, design):
    for optic in s.OPTICS:
        for swap in (False, True):
            yield (
                optic,
                swap,
                ev.community(
                    brains["visible"], brains["dark"], design, bodies=optic, swap=swap
                ),
            )


def contrast(outcomes, design):
    if set(outcomes) != {(k, swap) for k in s.OPTICS for swap in (False, True)}:
        raise ValueError("Incomplete optics or assignments")
    ordinary = torch.tensor(outcomes["visible", False]["founders"])
    values = {}
    for (optic, swap), raw in outcomes.items():
        measures = c.inspect(raw, design)["means"]
        labels = torch.tensor(raw["founders"])
        if not torch.equal(labels, ~ordinary if swap else ordinary):
            raise ValueError("Expected matched locations and exchanged assignments")
        values[optic, swap] = torch.tensor(measures["advantage"], dtype=torch.float64)
    paired = {k: (values[k, False] + values[k, True]) * 0.5 for k in s.OPTICS}
    paired["interaction"] = paired["visible"] - paired["dark"]
    paired["average"] = (paired["visible"] + paired["dark"]) * 0.5
    return {k: v.tolist() for k, v in paired.items()}


def summarize(rows, *, repeats=32768):
    if set(rows) != set(s.SEEDS):
        raise ValueError("Use all rounds and starting actors")
    by_start = {}
    pooled = {}
    positive = {}
    for label in ("visible", "dark", "interaction", "average"):
        x = torch.tensor([rows[k][label] for k in s.SEEDS], dtype=torch.float64)
        if x.ndim != 2 or x.size(1) == 0 or not x.isfinite().all():
            raise ValueError("Invalid comparison trajectory")
        # First dimension is round, second is starting actor, last is census.
        x = x.unflatten(0, (-1, len(r.SEEDS)))
        means = x.mean(0)
        by_start[label] = means.tolist()
        pooled[label] = means[1:]
        positive[label] = (x[:, 1:] > 0).sum((0, 1)).tolist()
    return {
        "starts": list(r.SEEDS),
        "populations": list(s.SEEDS),
        "pair": [rows[k] for k in s.SEEDS],
        "by_start": by_start,
        "positive_pairs": positive,
        "main": paired_curves(pooled, seed=BOOT, repeats=repeats),
    }


def study(
    out,
    *,
    root=s.ROOT,
    source=c.ROOT,
    seeds=s.SEEDS,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
    protocol=r.DEFAULT,
    design=ev.DEFAULT,
):
    rows = {}
    for seed, original in s.schedule(seeds):
        t = monotonic()
        world_seed = seed + 100
        brains = {
            k: s.read(
                root,
                seed,
                k,
                source=source,
                protocol=protocol,
                device="cpu" if audit and not reproduce else device,
            )
            for k in s.OPTICS
        }
        checksums = {
            k: hashlib.sha256((root / f"{k}-{seed}.json.gz").read_bytes()).hexdigest()
            for k in s.OPTICS
        }
        results = {}
        for optic, swap, sim in matches(brains, design):
            path = out / f"{optic}-{int(swap)}-{seed}.json.gz"
            settings = {
                "population_seed": seed,
                "starting_actor": original,
                "world_seed": world_seed,
                "worlds": design.worlds,
                "ticks": list(design.schedule),
                "counts": list(c.COUNTS),
                "population": asdict(design.population),
                "habitat": asdict(c.BASE),
                "test": optic,
                "swap": swap,
                "policies": checksums,
            }
            existing = audit or reproduce or (resume and path.exists())
            if existing:
                row = load(path)
                if row["settings"] != settings:
                    raise ValueError(
                        "Evaluation changed the actors, schedule or optics"
                    )
                if reproduce:
                    if row["device"] != str(device):
                        raise ValueError("Replay requires the original device")
                    if row["results"] != c.measure(sim.to(device), world_seed, design):
                        raise ValueError("Population replay changed")
            else:
                data = c.measure(sim.to(device), world_seed, design)
                row = {
                    "settings": settings,
                    "device": str(device),
                    "torch": str(torch.__version__),
                    "results": data,
                }
                c.inspect(data, design)
                save(path, row)
            results[optic, swap] = row["results"]
        rows[seed] = contrast(results, design)
        print(
            seed,
            original,
            *[(k, round(v[-1], 4)) for k, v in rows[seed].items()],
            "seconds",
            round(monotonic() - t, 1),
            flush=True,
        )
    if tuple(seeds) == s.SEEDS and protocol == r.DEFAULT and design == ev.DEFAULT:
        report = {"ticks": list(design.schedule), **summarize(rows)}
        path = out / "summary.json"
        if audit or reproduce:
            if report != load(path):
                raise ValueError("Estimates changed")
        else:
            save(path, report)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=s.ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/specialization-eval"))
    p.add_argument("--source", type=Path, default=c.ROOT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, choices=s.SEEDS, default=s.SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
