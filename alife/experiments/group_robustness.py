"""Scale, contact and prior-distribution controls for collective movement."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.analysis.movement import kinematics, over_time
from alife.core import RandomStream
from alife.experiments.collective import PRESSURES, SEEDS, read, simulation
from alife.experiments.group_tests import Test, averages, lethal, movement
from alife.habitats.pursuit import Arena
from alife.learning.evolution import Distribution
from alife.neural.steering import AngularPolicy
from alife.spatial import normalize


def geometry(arena):
    """Change one factor at a time except in the matched-density expansion."""
    return {
        "reference": arena,
        "harder": replace(arena, projection_steps=8),
        "pass_through": replace(arena, collisions=False),
        "large_sparse": replace(arena, side=arena.side * 2),
        "large_equal_density": replace(
            arena, side=arena.side * 2, count=arena.count * 4
        ),
        "crowded": replace(arena, count=arena.count * 2),
    }


@torch.no_grad()
def spatial_trial(arena, w, hidden, cfg, eye):
    sim = simulation(replace(arena, threat=False), w[None], hidden, eye=eye)
    state = sim.start(cfg.worlds, seed=cfg.seed)
    samples, travel = [], []
    for t in range(cfg.steps):
        state = sim(state).state
        if t < cfg.burn_in:
            continue
        body = state.groups["cohort"].body
        velocity = body["velocity"]
        travel.append(normalize(velocity).mean(1))
        if (t - cfg.burn_in) % cfg.every == 0:
            x = body["position"]
            measures = kinematics(arena.box, x, velocity, radius=cfg.radius)
            d = arena.box.displacement(x[:, :, None, :] - x[:, None, :, :]).norm(dim=-1)
            mask = torch.eye(arena.count, dtype=torch.bool, device=x.device)
            nearest = d.masked_fill(mask, torch.inf).amin(-1)
            # Mean deficit as a fraction of one body diameter.
            penetration = (1.0 - nearest / (2 * arena.radius)).clamp_min(0.0)
            measures["penetration"] = penetration.mean(-1)
            measures["penetration_gt_10"] = (penetration > 0.10).float().mean(-1)
            samples.append(measures)
    measured = over_time(samples, torch.stack(travel).mean(0))
    return averages({"free": {k: v.tolist() for k, v in measured.items()}})["free"]


def scale_study(root, device, cfg, *, seeds=SEEDS):
    records = []
    for seed in seeds:
        for pressure in PRESSURES:
            params, search, weights = read(root / f"{pressure}-intact-{seed}.json")
            w = weights.to(device)
            for name, arena in geometry(params).items():
                eyes = ["intact", "transparent"]
                if name in {"reference", "large_equal_density"}:
                    eyes.append("scrambled")
                for eye in eyes:
                    data = spatial_trial(arena, w, search.hidden, cfg, eye)
                    row = {
                        "seed": seed,
                        "pressure": pressure,
                        "setting": name,
                        "eye": eye,
                        "metrics": data,
                    }
                    if (
                        name in {"reference", "harder", "pass_through"}
                        and eye == "intact"
                    ):
                        sim = simulation(arena, w[None], search.hidden)
                        row["lethal"] = {
                            k: t.mean().item() for k, t in lethal(sim, cfg).items()
                        }
                    records.append(row)
                print(seed, pressure, name, flush=True)
    return {
        "design": asdict(cfg),
        "records": records,
        "device": device,
        "torch": str(torch.__version__),
    }


def prior(device, *, count=256, replicas=8, block=32):
    cfg = Test(seed=95087, worlds=replicas * block)
    if count % block or min(count, replicas, block) < 1:
        raise ValueError("Use equal positive blocks for the prior sample")
    arena = Arena()
    policy = AngularPolicy(arena.rays)
    d = Distribution.start(policy.dimensions, 0.55, device)
    weights = d.sample(count, RandomStream(35983, device, "prior"))
    records = []
    for batch in weights.split(block):
        sim = simulation(replace(arena, threat=False), batch, replicates=replicas)
        measurements = movement(sim, cfg)
        for label, level in PRESSURES.items():
            sim = simulation(
                replace(arena, interference=level), batch, replicates=replicas
            )
            measurements[label] = lethal(sim, cfg)["survival"]
        # Convert to CPU once. Replicates share scenarios across all policies.
        values = {
            key: v.reshape(block, replicas).tolist() for key, v in measurements.items()
        }
        for i in range(block):
            record = {k: v[i] for k, v in values.items()}
            records.append(averages({"prior": record})["prior"])
        print("prior", len(records), flush=True)
    return {
        "design": asdict(cfg),
        "replicates": replicas,
        "seed": 35983,
        "records": records,
        "device": device,
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", choices=("scale", "prior"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("runs/collective"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--worlds", type=int, default=64)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.test == "scale":
        cfg = Test(steps=384, burn_in=192, every=12, worlds=args.worlds, seed=94559)
        result = scale_study(args.root, args.device, cfg, seeds=args.seeds)
    else:
        result = prior(args.device)
    path = args.out or Path(f"runs/group-{args.test}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
