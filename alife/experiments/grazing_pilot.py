"""Reconstruct the initial surface calibration before selection."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.analysis.movement import kinematics
from alife.core import RandomStream
from alife.experiments.archive import save
from alife.experiments.grazing import ARENA, BARE, GROUND, LAYER, build, policy

METRICS = ("polarization", "nearest_distance", "largest_component", "overlap_10pct")
WEIGHTS, WORLD = 149003, 149006
OPTIONS = {
    "covered": LAYER,
    "bare": BARE,
    "no-persistence": replace(LAYER, closure=1.0),
}


@torch.inference_mode()
def calibrate(device="cpu", *, candidates=128, trials=4, steps=192):
    if min(candidates, trials, steps) <= 0:
        raise ValueError("Use positive candidate, trial and tick counts")
    arena = replace(ARENA, lethal=False, projection_steps=4)
    ground = replace(GROUND, cost=0.04)
    weights = (
        RandomStream(WEIGHTS, device, "pilot").normal(candidates, policy().dimensions)
        * 0.55
    )
    results = {}
    for name, cover in OPTIONS.items():
        engine = build(
            weights, arena=arena, cover=cover, ground=ground, replicas=trials
        )
        state = engine.start(candidates * trials, seed=WORLD)
        incomes, geometry = [], []
        for t in range(steps):
            step = engine(state)
            state = step.state
            incomes.append(step.records["cohort"].events["received"])
            if t >= steps // 2 and t % 4 == 0:
                b = state.groups["cohort"].body
                stats = kinematics(
                    arena.box, b["position"], b["velocity"], diameter=2 * arena.radius
                )
                geometry.append(torch.stack([stats[k] for k in METRICS], -1))
        if not geometry:
            raise ValueError(
                "Increase the horizon to include at least one motion reading"
            )
        income = torch.stack(incomes)
        readings = torch.stack(geometry).mean(0).view(candidates, trials, -1)
        gain = income.mean((0, 2)).view(candidates, trials)
        low = (income - ground.cost).cumsum(0).amin(0)
        results[name] = {
            "cover": asdict(cover),
            "income": gain.tolist(),
            "motion": readings.tolist(),
            "minimum_cumulative_net": low.view(candidates, trials, -1).tolist(),
        }
    return {
        "device": str(device),
        "arena": asdict(arena),
        "ground": asdict(ground),
        "seeds": {"weights": WEIGHTS, "world": WORLD},
        "steps": steps,
        "weights": weights.tolist(),
        "columns": METRICS,
        "results": results,
    }


def describe(data):
    """Summarize controller means. Four starts per controller in the pilot."""
    for name, trial in data["results"].items():
        income = torch.tensor(trial["income"]).mean(1)
        shape = torch.tensor(trial["motion"]).mean(1)
        print(name, "median", round(float(income.quantile(0.5)), 6))
        for i in income.topk(min(5, len(income))).indices:
            print(
                int(i),
                round(float(income[i]), 6),
                [round(float(x), 4) for x in shape[i]],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/grazing-pilot.json.gz"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = calibrate(args.device)
    describe(data)
    save(args.out, data)
