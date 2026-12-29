"""Compare movement toward an intake record with movement toward a source."""

import argparse
from pathlib import Path

import torch

from alife.analysis import wayfinding as w
from alife.analysis.estimates import paired_blocks
from alife.analysis.exploration import DESIGN
from alife.analysis.heading import measure
from alife.experiments.archive import load, save
from alife.experiments.odometry import SEEDS

ARMS = ("intact", "erase", "reverse", "uniform")
BOOT = 827202
ROOT = Path("results/odometry/evaluation")


def inspect(data, design=DESIGN):
    out = {}
    for body, terrain in w.h.SPACES.items():
        layout = w.board(data[body]["layout"], terrain, design)
        for motion in w.MOTION:
            disturbed = motion == "disturbed"
            for arm in ARMS:
                raw = data[body]["records"][motion][arm]
                motor, effects = w.recover(raw, layout, terrain, design, disturbed)
                result = measure(
                    motor, effects, layout, disturbed, begin=design.end // 2
                )
                out.update({f"{body}.{motion}.{arm}.{k}": v for k, v in result.items()})
    return out


def study(root=ROOT, *, audit=False, seeds=SEEDS, output=None, repeats=32768):
    if output is None:
        if seeds != SEEDS or repeats != 32768:
            raise ValueError("Keep exploratory runs separate from the full sample")
        output = root / "heading.json"
    fits = {seed: inspect(load(root / f"{seed}.json.gz")["records"]) for seed in seeds}
    stats = paired_blocks(fits, seeds, development=1, seed=BOOT, repeats=repeats)
    if audit:
        if load(output) != stats:
            raise ValueError("Changed heading statistics")
    else:
        save(output, stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(1)
    stats = study(**vars(parser.parse_args()))
    for k, row in stats["estimates"].items():
        if k.endswith((".center", ".endpoint")):
            print(k, round(row["mean"][0], 4))
