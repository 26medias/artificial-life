"""Within-arena survival when peer-visible and peer-blind phenotypes coexist."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

from alife.core import Engine, Genome, Organism, Sensor, select
from alife.experiments.collective import PRESSURES, SEEDS, read
from alife.experiments.group_tests import Test
from alife.habitats.pursuit import AngularEye, HeadingBody, Pursuit
from alife.neural.steering import AngularPolicy


class MixedFounders(Genome):
    """Random assignment of the two fixed phenotypes within each world."""

    def __init__(self, visible, blind, number):
        super().__init__()
        self.register_buffer("visible", visible)
        self.register_buffer("blind", blind)
        self.number = number

    def founders(self, layout, rng):
        if not 0 <= self.number <= layout.slots:
            raise ValueError("Invalid mixture")
        full = rng.fork("mixture").uniform(*layout.shape).argsort(-1) < self.number
        weights = select(full, self.visible.expand(*layout.shape, -1), self.blind)
        return {"full": full, "steering": weights}


class MixedSight(Sensor):
    """Select a receptor type per individual without exposing another's type."""

    def __init__(self, arena, mode):
        super().__init__()
        self.intact = AngularEye(arena)
        self.filtered = AngularEye(arena, mode)

    def forward(self, state, group, rng):
        full = state.groups[group].genes["full"]
        a = self.intact(state, group, rng)
        b = self.filtered(state, group, rng)
        return {k: select(full, x, b[k]) for k, x in a.items()}


def mixed_simulation(arena, visible, blind, number, hidden, mode="transparent"):
    organism = Organism(
        arena.count,
        MixedSight(arena, mode),
        AngularPolicy(arena.rays, hidden),
        HeadingBody(arena),
        MixedFounders(visible, blind, number),
    )
    return Engine(Pursuit(arena), {"cohort": organism}).to(visible.device)


@torch.no_grad()
def durations(sim, cfg):
    state = sim.start(cfg.worlds, seed=cfg.seed)
    group = state.groups["cohort"]
    full = group.genes["full"]
    # Keep the initial assignment. Dead rows no longer hold genes.
    duration = torch.zeros_like(group.age)
    for _ in range(cfg.steps):
        state = sim(state).state
        duration += state.groups["cohort"].alive
    return full, duration.float() / cfg.steps


def contest(sim, cfg):
    full, values = durations(sim, cfg)
    if not full.any(1).all() or full.all(1).any():
        raise ValueError("A contest requires both phenotypes in each world")

    def average(mask):
        return (values * mask).sum(1) / mask.sum(1)

    a, b = average(full), average(~full)
    d = a - b
    return {
        "visible": a.mean().item(),
        "blind": b.mean().item(),
        "difference": d.mean().item(),
        "paired_se": (d.std() / len(d) ** 0.5).item(),
        "world_differences": d.tolist(),
    }


def study(root, device, cfg, *, seeds=SEEDS, occlusion=False):
    records = []
    for seed in seeds:
        for label in PRESSURES:
            arena, search, v = read(root / f"{label}-intact-{seed}.json")
            other, cfg_b, b = read(root / f"{label}-transparent-{seed}.json")
            if arena != other or search != cfg_b:
                raise ValueError("The phenotypes must share an environment")
            v, b = v.to(device), b.to(device)
            arms = [("trained", b, "transparent"), ("acute", v, "transparent")]
            if occlusion:
                cfg_a, cfg_c, c = read(root / f"{label}-occluded-{seed}.json")
                if cfg_a != arena or cfg_c != search:
                    raise ValueError("Mismatched occlusion condition")
                arms.extend(
                    [
                        ("occluded_trained", c.to(device), "occluded"),
                        ("occluded_acute", v, "occluded"),
                    ]
                )
            for kind, weights, mode in arms:
                for n in (1, arena.count // 2, arena.count - 1):
                    sim = mixed_simulation(arena, v, weights, n, search.hidden, mode)
                    result = contest(sim, cfg)
                    records.append(
                        {
                            "pressure": label,
                            "seed": seed,
                            "control": kind,
                            "visible_count": n,
                            "cohort_size": arena.count,
                            **result,
                        }
                    )
                print(
                    seed,
                    label,
                    kind,
                    [round(r["difference"], 4) for r in records[-3:]],
                    flush=True,
                )
    summary = []
    keys = ["pressure", "control", "visible_count"]
    for label in sorted({tuple(row[k] for k in keys) for row in records}):
        rows = [r for r in records if tuple(r[k] for k in keys) == label]
        diff = [r["difference"] for r in rows]
        summary.append(
            {
                **dict(zip(keys, label, strict=True)),
                "mean": mean(diff),
                "min": min(diff),
                "max": max(diff),
            }
        )
    return {
        "design": asdict(cfg),
        "device": device,
        "torch": str(torch.__version__),
        "summary": summary,
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("runs/collective"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--worlds", type=int, default=384)
    p.add_argument("--out", type=Path, default=Path("runs/group-mixture.json"))
    p.add_argument("--occlusion", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    data = study(
        args.root,
        args.device,
        Test(worlds=args.worlds, seed=110719),
        seeds=args.seeds,
        occlusion=args.occlusion,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
