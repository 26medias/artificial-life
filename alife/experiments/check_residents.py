"""Reconstruct training curves and check neutral label imbalance after competition."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.estimates import label_flips
from alife.experiments import evaluate_residents as ev
from alife.experiments import residents as r
from alife.experiments.archive import load, save

METRICS = ("net", "effort", "gain", "harm", "occupancy", "births", "deaths")
SEED = 164153


def training(root):
    curves = {}
    batches = None
    for mode in r.MODES:
        curves[mode] = {}
        for seed in r.SEEDS:
            row = load(root / f"{mode}-{seed}.json.gz")["curve"]
            steps = [t["batch"] for t in row]
            if batches is None:
                batches = steps
            if steps != batches:
                raise ValueError("Unequal training intervals")
            curves[mode][str(seed)] = {k: [t[k] for t in row] for k in METRICS}
    return {"updates": batches, "curves": curves}


def imbalance(raw, design=ev.DEFAULT):
    """Hold the founder partitions and all life histories fixed, then flip their labels."""
    if len(raw) != len(r.SEEDS) - 1:
        raise ValueError("Keep the developmental fit separate")
    samples = []
    idx = ev.c.COUNTS.index("resident_ticks")
    for fit in raw:
        reference = fit["visible"]["founders"]
        responses = []
        for name in ev.ALL:
            member = fit[name]
            if member["founders"] != reference:
                raise ValueError(
                    "Neutral founder assignments must match across controls"
                )
            life = torch.tensor(member["counts"][-1], dtype=torch.float64)[..., idx]
            if (
                life.shape != (design.worlds, 2)
                or life.min() < design.population.founders // 2
            ):
                raise ValueError("Expected resident counts for both labels")
            responses.append((life[:, 0] - life[:, 1]) / life.sum(1))
        samples.append(torch.stack(responses, -1))
    return {"order": list(ev.ALL), **label_flips(torch.cat(samples), seed=SEED)}


def report(root, *, audit=False):
    data = root / "evaluation"
    all_runs = []
    advantages = []
    max_error = 0.0
    for seed in r.SEEDS:
        raw = {
            name: load(data / f"{name}-{seed}.json.gz")["results"]
            for name in ev.treatments()
        }
        row = ev.combine(raw)
        advantages.append({k: row["match_" + k]["advantage"][-1] for k in ev.OPPONENTS})
        for result in raw.values():
            max_error = max(max_error, ev.c.inspect(result, ev.DEFAULT)["energy_error"])
        all_runs.append(raw)
    neutral = imbalance(all_runs[1:])
    means = load(data / "summary.json")["main"]["means"]
    for k, x in zip(ev.ALL, neutral["observed"], strict=True):
        if abs(means[k]["advantage"][-1] - x) > 1e-7:
            raise ValueError("Founder contrast differs from the original study")
    output = {
        **training(root / "policies"),
        "seeds": list(r.SEEDS),
        "advantages": advantages,
        "neutral": neutral,
        "max_error": max_error,
    }
    path = data / "checks.json"
    if audit:
        if output != load(path):
            raise ValueError("The label check or training summaries changed")
    else:
        save(path, output)
    print(neutral)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/residents"))
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    report(**vars(parser.parse_args()))
