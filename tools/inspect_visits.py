"""Post hoc visit spacing on continuous ground and the earlier grid."""

import argparse
from pathlib import Path

import torch

from alife.analysis import exploration as x
from alife.analysis import wayfinding as w
from alife.analysis.estimates import paired_blocks
from alife.analysis.recurrence import paired_visits
from alife.experiments.archive import load, save
from alife.experiments.exploration import SEEDS

WINDOWS = (4, 8, 15, 32, 64)
ARMS = ("own", "p0", "p32")
BOOT = 717202


def record(out, prefix, effects):
    events = effects[len(effects) // 2 :, :, 1:3]
    rates = paired_visits(events, horizon=WINDOWS[-1], windows=WINDOWS)
    out.update({prefix + "." + key: value for key, value in rates.items()})


def inspect(continuous, grid, design=x.DESIGN):
    out = {}
    for body, terrain in w.h.SPACES.items():
        data = continuous[body]
        layout = w.board(data["layout"], terrain, design)
        space = x.h.SPACES[body]
        start, targets, graph = x.r.board(grid[body]["layout"], space, design.worlds)
        full = torch.full((design.worlds, 2), x.s.LEVELS, dtype=torch.long)
        for arm in ARMS:
            for motion in w.MOTION:
                raw = data["records"][motion][arm]
                _, effects = w.recover(
                    raw, layout, terrain, design, motion == "disturbed"
                )
                record(out, f"{body}.{motion}.{arm}", effects)
            raw = grid[body]["records"]["distinct"][arm]
            _, effects = x.s.recover(
                raw, start, graph, targets, full, design.end, design
            )
            record(out, f"{body}.grid.{arm}", effects)
    return out


def study(root, grid, *, audit=False, seeds=SEEDS, output=None, repeats=32768):
    fits = {}
    for seed in seeds:
        name = f"{seed}.json.gz"
        fits[seed] = inspect(load(root / name)["records"], load(grid / name)["records"])
    stats = paired_blocks(fits, seeds, development=1, seed=BOOT, repeats=repeats)
    stats["windows"] = list(WINDOWS)
    if output is None:
        if seeds != SEEDS or repeats != 32768:
            raise ValueError("Keep exploratory runs separate from the full sample")
        output = root / "visits.json"
    if audit:
        if load(output) != stats:
            raise ValueError("Changed return statistics")
    else:
        save(output, stats)
    for key, row in stats["estimates"].items():
        if ".own." in key and key.endswith((".other", ".same")):
            print(key, *(f"{v:.5f}" for v in row["mean"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/wayfinding"))
    parser.add_argument(
        "--grid", type=Path, default=Path("results/exploration/evaluation")
    )
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
