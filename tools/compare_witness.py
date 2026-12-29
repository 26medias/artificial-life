"""Compare sampling methods with common initialization and test histories."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.estimates import paired_blocks
from alife.experiments import evaluate_witness as test
from alife.experiments import witness as train
from alife.experiments.archive import load, save

ROOT = Path("results/witness")
MODES = ("independent", "paired")


def compare(root, seed, *, design=test.a.DESIGN, fit=train.learn.FIT):
    pair = {}
    reference = None
    for name, base in zip(MODES, (root, root / "paired"), strict=True):
        training = replace(fit, paired=name == "paired")
        policies = base / "policies"
        train.read(seed, policies=policies, fit=training)
        trial = test.experiment(policies, training)
        path = base / "evaluation"
        samples = load(path / f"{seed}.json.gz")
        draws = samples["records"]["draw"]
        if reference is not None and reference != draws:
            raise ValueError("Unmatched test draws")
        reference = draws
        pair[name] = trial.trial(seed, path, design=design, audit=True)
    result = {}
    for name, values in pair.items():
        result.update({f"{name}.{key}": v for key, v in values.items()})
    for key, v in pair["paired"].items():
        result[f"difference.{key}"] = v - pair["independent"][key]
    return result


def study(root=ROOT, *, audit=False):
    rows = {seed: compare(root, seed) for seed in train.SEEDS}
    # Keep the original column order and batch widths. Changing the shape
    # of the matrix product can change the last bit of a bootstrap quantile.
    data = {"fits": {}, "estimates": {}}
    for name, base in zip(
        (*MODES, "difference"), (root, root / "paired", None), strict=True
    ):
        prefix = name + "."
        group = {
            seed: {
                k.removeprefix(prefix): v
                for k, v in values.items()
                if k.startswith(prefix)
            }
            for seed, values in rows.items()
        }
        stats = paired_blocks(group, train.SEEDS, development=1, seed=test.BOOT)
        if base is not None and stats != load(base / "evaluation" / "summary.json"):
            raise ValueError("Changed single-method summary")
        for field, value in stats.items():
            if field in ("fits", "estimates"):
                data[field].update({prefix + k: v for k, v in value.items()})
            else:
                data[field] = value
    path = root / "comparison.json"
    if audit:
        if load(path) != data:
            raise ValueError("Changed sampling comparison")
    else:
        save(path, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(1)
    stats = study(**vars(parser.parse_args()))
    for label in (*MODES, "difference"):
        row = stats["estimates"][label + ".visible.gap"]
        print(
            label,
            *[round(100 * x, 4) for x in (row["mean"][0], *row["percentiles"][0])],
        )
