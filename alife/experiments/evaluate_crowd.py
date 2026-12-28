"""Paired effects of selection on unscheduled contact and subsequent flows."""

import argparse
from pathlib import Path

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments.archive import save
from alife.experiments.crowd import ORIGINS, PLACES, SCENES, study
from alife.experiments.navigation import SEEDS
from alife.experiments.select_resemblance import ROOT

BOOT = 141031


def summarize(records, seeds):
    """Keep the fit as the replication unit. Reduce over all issued worlds."""
    metrics = list(records[seeds[0], SCENES[0], PLACES[0], ORIGINS[0]])
    cells = {}
    for scene in SCENES:
        for placement in PLACES:
            for origin in ORIGINS:
                cell = []
                for seed in seeds:
                    row = records[seed, scene, placement, origin]
                    cell.append(torch.stack([row[k].double().mean() for k in metrics]))
                cells[f"{scene}_{placement}_{origin}"] = torch.stack(cell)
    contrasts = {}
    for scene in SCENES:
        for placement in PLACES:
            label = f"{scene}_{placement}"
            contrasts[label] = cells[f"{label}_selected"] - cells[f"{label}_neutral"]
            if scene != "intact":
                contrasts[f"{label}_minus_intact"] = (
                    contrasts[label] - contrasts[f"intact_{placement}"]
                )
        contrasts[f"{scene}_four_minus_one"] = (
            contrasts[f"{scene}_four"] - contrasts[f"{scene}_one"]
        )
    report = paired_curves(contrasts, seed=BOOT, repeats=32768)
    effects = {}
    for key, values in report.pop("estimates").items():
        effects[key] = {
            k: {
                "differences": contrasts[key][:, i].tolist(),
                **{s: v[i] for s, v in values.items()},
            }
            for i, k in enumerate(metrics)
        }
    by_fit = {
        key: {k: matrix[:, i].tolist() for i, k in enumerate(metrics)}
        for key, matrix in cells.items()
    }
    means = {
        key: {k: float(matrix[:, i].mean()) for i, k in enumerate(metrics)}
        for key, matrix in cells.items()
    }
    return {
        **report,
        "seeds": list(seeds),
        "means": means,
        "by_fit": by_fit,
        "effects": effects,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=Path("results/discovery"))
    p.add_argument("--reference", type=Path, default=Path("results/resemblance"))
    p.add_argument("--out", type=Path, default=Path("results/crowd"))
    args = p.parse_args()
    data = study(**vars(args), device="cpu", audit=True)
    save(args.out / "summary.json", summarize(data, SEEDS))
