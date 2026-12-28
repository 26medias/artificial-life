"""Post hoc check for repeatedly visiting just one of the two nutrient sites."""

import argparse
from pathlib import Path

import torch

from alife.analysis import sustenance as s
from alife.analysis.estimates import paired_blocks
from alife.experiments.archive import load, save
from alife.experiments.route_trials import SEEDS

BOOT = 507202


def inspect(records, design=s.DESIGN):
    rows = {}
    full = torch.full((design.worlds, 2), s.LEVELS, dtype=torch.long)
    for body, space in s.h.SPACES.items():
        data = records[body]
        start, targets, graph = s.r.board(data["layout"], space, design.worlds)
        for texture in s.f.TEXTURES:
            group = {}
            for arm in (*s.ACTIVE, *s.FIXED):
                raw = data["records"][texture][arm]
                _, effects = s.recover(
                    raw, start, graph, targets, full, design.end, design
                )
                rates = s.acquisition(effects[..., 1:3], design.period)
                group.update({arm + "." + k: v for k, v in rates.items()})
            rows[body + "." + texture] = group
    groups = {"all": s.f.average(list(rows.values()))}
    for texture in s.f.TEXTURES:
        groups[texture] = s.f.average([rows[b + "." + texture] for b in s.h.SPACES])
    groups.update(rows)
    return {
        prefix + "." + k: v for prefix, row in groups.items() for k, v in row.items()
    }


def study(root, audit=False):
    fits = {seed: inspect(load(root / f"{seed}.json.gz")["records"]) for seed in SEEDS}
    result = paired_blocks(fits, SEEDS, development=0, seed=BOOT)
    target = root / "discovery.json"
    if audit:
        if result != load(target):
            raise ValueError("Cumulative encounter results changed")
    else:
        save(target, result)
    for arm in (*s.ACTIVE, *s.FIXED):
        rate = result["estimates"]["all." + arm + ".both"]
        print(arm, *(f"{x:.5f}" for x in rate["mean"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/sustenance"))
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
