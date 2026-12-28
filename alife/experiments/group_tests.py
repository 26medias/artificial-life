"""Independent survival, group geometry and motion assays for steering policies."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean, stdev

import torch

from alife.analysis.movement import kinematics, over_time
from alife.core import RandomStream
from alife.experiments.collective import PRESSURES, SEEDS, read, simulation
from alife.habitats.pursuit import AngularEye, Arena
from alife.learning.evolution import Distribution
from alife.spatial import normalize


@dataclass(frozen=True)
class Test:
    seed: int = 90173
    worlds: int = 256
    steps: int = 192
    burn_in: int = 96
    every: int = 6
    radius: float = 0.65

    def __post_init__(self):
        if (
            not 0 <= self.burn_in < self.steps
            or min(self.worlds, self.every, self.radius) <= 0
        ):
            raise ValueError("Invalid evaluation design")


@torch.no_grad()
def lethal(sim, cfg):
    state = sim.start(cfg.worlds, seed=cfg.seed)
    census = []
    attempts = []
    for _ in range(cfg.steps):
        state = sim(state).state
        census.append(state.groups["cohort"].size)
        attempts.append(state.fields["attempt"])
    count = sim.habitat.cfg.count
    size = torch.stack(census).float()
    attacks = torch.stack(attempts).float().sum(0)
    return {
        "survival": size.mean(0) / count,
        "terminal": size[-1] / count,
        "attempts": attacks,
        "captures": count - size[-1],
    }


@torch.no_grad()
def movement(sim, cfg, *, diameter=None):
    arena = sim.habitat.cfg
    if arena.lethal and arena.threat:
        raise ValueError("Movement tests require a fixed census")
    state = sim.start(cfg.worlds, seed=cfg.seed)
    samples = []
    travel = []
    for i in range(cfg.steps):
        state = sim(state).state
        if i < cfg.burn_in:
            continue
        body = state.groups["cohort"].body
        travel.append(normalize(body["velocity"]).mean(1))
        if (i - cfg.burn_in) % cfg.every == 0:
            samples.append(
                kinematics(
                    arena.box,
                    body["position"],
                    body["velocity"],
                    radius=cfg.radius,
                    diameter=diameter,
                )
            )
    if not state.groups["cohort"].alive.all():
        raise RuntimeError("Census changed during movement assay")
    return over_time(samples, torch.stack(travel).mean(0))


def measure(arena: Arena, weights, hidden, cfg, *, eye="intact"):
    def setup(spec):
        return simulation(spec, weights[None], hidden, eye=eye)

    return {
        "lethal": lethal(setup(arena), cfg),
        "absent": movement(setup(replace(arena, threat=False)), cfg),
        "pursued": movement(setup(replace(arena, lethal=False)), cfg),
    }


def controls(search, dimensions, seed, device):
    """Initial and random-selection references matched to the mutation law."""
    dist = Distribution.start(dimensions, search.spread, device)
    first = None
    for t in range(search.generations):
        rng = RandomStream(seed, device, "search", str(t))
        population = dist.sample(search.candidates, rng.fork("mutation"))
        if first is None:
            first = population[0].clone()
        scores = rng.fork("neutral").uniform(search.candidates)
        dist = dist.select(
            population, scores, search.elite, rate=search.rate, floor=search.floor
        )
    return {
        "straight": torch.zeros_like(dist.center),
        "unselected": first,
        "neutral": dist.center,
    }


def materialize(raw):
    return {
        task: {name: x.detach().cpu().tolist() for name, x in values.items()}
        for task, values in raw.items()
    }


def averages(data):
    result = {}
    for task, values in data.items():
        summary = {}
        for key, items in values.items():
            if key in {"local_alignment", "local_excess"}:
                items = [
                    x
                    for x, valid in zip(items, values["local_defined"], strict=True)
                    if valid
                ]
            summary[key] = mean(items) if items else None
        result[task] = summary
    return result


def describe(values):
    valid = [x for x in values if x is not None]
    if not valid:
        return None
    return {
        "mean": mean(valid),
        "min": min(valid),
        "max": max(valid),
        "sd": stdev(valid) if len(valid) > 1 else None,
    }


def summarize(records):
    def summarize_arm(rows):
        measures = {}
        for assay, metrics in rows[0].items():
            measures[assay] = {
                k: describe([r[assay][k] for r in rows]) for k in metrics
            }
        return measures

    result = {}
    for pressure in sorted({r["pressure"] for r in records}):
        selected = [r["arms"] for r in records if r["pressure"] == pressure]
        aggregate = {
            arm: summarize_arm([r[arm] for r in selected]) for arm in selected[0]
        }
        effects = {}
        for arm in selected[0]:
            if arm == "intact":
                continue
            differences = []
            for r in selected:
                row = {}
                for assay, metrics in r[arm].items():
                    reference = r["intact"][assay]
                    row[assay] = {
                        k: (
                            reference[k] - v
                            if reference[k] is not None and v is not None
                            else None
                        )
                        for k, v in metrics.items()
                    }
                differences.append(row)
            effects[arm] = summarize_arm(differences)
        result[pressure] = {"arms": aggregate, "intact_minus": effects}
    return result


def study(
    root, out, device, cfg, *, seeds=SEEDS, pressures=tuple(PRESSURES), occlusion=False
):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for seed in seeds:
        for name in pressures:
            arena, search, weights = read(root / f"{name}-intact-{seed}.json")
            other, cfg_other, blind = read(root / f"{name}-transparent-{seed}.json")
            if (
                arena != other
                or search != cfg_other
                or arena.interference != PRESSURES[name]
            ):
                raise ValueError("Incompatible conditions")
            weights = weights.to(device)
            arms = {mode: (weights, mode) for mode in AngularEye.modes}
            arms["blind_training"] = (blind.to(device), "transparent")
            if occlusion:
                a, c, filtered = read(root / f"{name}-occluded-{seed}.json")
                if a != arena or c != search:
                    raise ValueError("Incompatible occlusion control")
                arms["occluded_training"] = (filtered.to(device), "occluded")
            for key, w in controls(search, len(weights), seed, device).items():
                arms[key] = (w, "intact")
            data = {}
            for key, (w, eye) in arms.items():
                test = measure(arena, w, search.hidden, cfg, eye=eye)
                data[key] = materialize(test)
            alternate = replace(arena, interference=1.0 - arena.interference)
            sim = simulation(alternate, weights[None], search.hidden)
            data["other_pressure"] = materialize({"lethal": lethal(sim, cfg)})
            means = {k: averages(v) for k, v in data.items()}
            path = out / f"{name}-{seed}.json.gz"
            text = json.dumps(data, separators=(",", ":"), allow_nan=False)
            path.write_bytes(gzip.compress(text.encode(), mtime=0))
            records.append({"seed": seed, "pressure": name, "arms": means})
            print(
                seed,
                name,
                "survival",
                *[
                    round(means[k]["lethal"]["survival"], 4)
                    for k in ("intact", "transparent", "blind_training")
                ],
                "absent",
                *[
                    round(means["intact"]["absent"][k], 4)
                    for k in ("polarization", "nearest_distance", "local_excess")
                ],
                flush=True,
            )
    summary = {
        "test": asdict(cfg),
        "device": device,
        "torch": str(torch.__version__),
        "results": summarize(records),
        "records": records,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/collective"))
    p.add_argument("--out", type=Path, default=Path("runs/group-tests"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument(
        "--pressures", nargs="+", choices=tuple(PRESSURES), default=tuple(PRESSURES)
    )
    p.add_argument("--worlds", type=int, default=Test.worlds)
    p.add_argument("--test-seed", type=int, default=Test.seed)
    p.add_argument("--occlusion", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.device,
        Test(worlds=args.worlds, seed=args.test_seed),
        seeds=args.seeds,
        pressures=args.pressures,
        occlusion=args.occlusion,
    )
