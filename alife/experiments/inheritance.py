"""Individual selection on inherited receptor placement and paired transplantation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import torch

from alife.core import Genome, Layout, Population, RandomStream, Trait, gather
from alife.experiments.adaptation import SEEDS, restore
from alife.experiments.mosaic import LIFE, POLICIES, Testbed, evaluate, system

MOTORS = (0.15, 0.55)
TRAIT = Trait(0.45, spread=0.28, mutation=0.04, low=0.0, high=1.0, shape=(1,))
ECOLOGY = replace(LIFE, steps=1600, initial=16, capacity=32, regrowth=0.12, seed=61231)
GARDEN = replace(Testbed(), regrowth=0.12, seed=70039)


class Redraw(Genome):
    """Break parent-offspring correlation while preserving the founder law."""

    def inherit(self, parents, rng):
        first = next(iter(parents.values()))
        layout = Layout(*first.shape[:2], device=first.device, dtype=first.dtype)
        return self.founders(layout, rng)


class Transplant(Genome):
    """Start a new life from inherited channels alone."""

    def __init__(self, genes):
        super().__init__()
        self.names = list(genes)
        for k, v in genes.items():
            self.register_buffer(k, v.detach().clone())

    def founders(self, layout, rng):
        values = {k: getattr(self, k) for k in self.names}
        if any(v.shape[:2] != layout.shape for v in values.values()):
            raise ValueError("Transplant shape mismatch")
        return values


def sample_genes(pop: Population, quantiles):
    """Draw living genomes with replacement. Empty worlds are excluded later."""
    order = (~pop.alive).long().argsort(dim=1, stable=True)
    rank = (quantiles * pop.size[:, None]).long().clamp_max(order.shape[1] - 1)
    slot = order.gather(1, rank)
    return {k: gather(value, slot) for k, value in pop.genes.items()}


def population_stats(pop, motor):
    active = pop.alive

    def avg(x):
        return (x * active).sum(1) / pop.size.clamp_min(1)

    return {
        "size": pop.size,
        "generation": avg(pop.generation),
        **{k: avg(v[..., 0]) for k, v in pop.genes.items()},
        **{k + "_error": avg((v[..., 0] - motor).abs()) for k, v in pop.genes.items()},
    }


def aggregate_stats(stats):
    present = stats["size"] > 0
    return {
        "surviving": present.sum().item(),
        **{
            k: v.float().mean().item()
            if k == "size"
            else (v[present].mean().item() if present.any() else None)
            for k, v in stats.items()
        },
    }


def new_world(brain, cfg, motor, genome, device):
    sim = system(brain, "inertia", cfg, genome=genome)
    sim.groups["agents"].body.inertia = motor
    return sim.to(device)


@torch.no_grad()
def run(
    brain, cfg, worlds, device, motor, *, inherit=True, garden=GARDEN, interval=100
):
    genome = (Genome if inherit else Redraw)(drift=TRAIT, marker=TRAIT)
    sim = new_world(brain, cfg, motor, genome, device)
    state = sim.start(worlds, seed=cfg.seed)
    first = state.groups["agents"]
    before = population_stats(first, motor)
    census = [{"tick": 0, **aggregate_stats(before)}]
    births = torch.zeros_like(first.size)
    deaths = torch.zeros_like(births)
    for t in range(1, cfg.steps + 1):
        step = sim(state)
        rec = step.records["agents"]
        births += rec.newborn.sum(1)
        deaths += rec.died.sum(1)
        state = step.state
        if t % interval == 0 or t == cfg.steps:
            census.append(
                {
                    "tick": t,
                    **aggregate_stats(population_stats(state.groups["agents"], motor)),
                }
            )
    final = state.groups["agents"]
    after = population_stats(final, motor)
    if not torch.equal(first.size + births - deaths, final.size):
        raise RuntimeError("Population ledger failed")
    if not (final.age[final.alive] < sim.habitat.budget.lifespan).all():
        raise RuntimeError("Unexpected lifespan")
    survivors = final.size > 0
    q = RandomStream(garden.seed, device, "transplant").uniform(worlds, garden.capacity)
    source = {"founder": sample_genes(first, q), "final": sample_genes(final, q)}
    trials = {}
    for target in MOTORS:
        values = {}
        for origin, genes in source.items():
            test = new_world(brain, garden, target, Transplant(genes), device)
            metrics = evaluate(test, garden, worlds)
            values[origin] = torch.tensor(metrics["worlds_net"], device=device)
        label = "home" if motor == target else "away"
        trials[label + "_founder"] = values["founder"]
        trials[label + "_final"] = values["final"]
        trials[label + "_difference"] = values["final"] - values["founder"]
    trials["specificity"] = trials["home_difference"] - trials["away_difference"]
    paired = {
        **{"initial_" + k: v for k, v in before.items()},
        **{"final_" + k: v for k, v in after.items()},
        **{
            k + "_reduction": before[k + "_error"] - after[k + "_error"]
            for k in first.genes
        },
        **trials,
    }
    paired["excess_reduction"] = paired["drift_reduction"] - paired["marker_reduction"]
    rows = {k: v[survivors].tolist() for k, v in paired.items()}
    return {
        "surviving_worlds": survivors.nonzero(as_tuple=True)[0].tolist(),
        "births": births.tolist(),
        "deaths": deaths.tolist(),
        "final_size": final.size.tolist(),
        "census": census,
        "paired": rows,
        "means": {k: (mean(v) if v else None) for k, v in rows.items()},
    }


def study(root, device, *, seeds=SEEDS, worlds=96, cfg=ECOLOGY):
    runs = []
    for seed in seeds:
        brain, spec = restore(root / f"hybrid-{seed}.json.gz")
        if spec["method"] != "hybrid" or spec["seed"] != seed:
            raise ValueError("Mismatched policy")
        for motor in MOTORS:
            for inherit in (True, False):
                result = run(brain, cfg, worlds, device, motor, inherit=inherit)
                print(
                    seed,
                    motor,
                    "inherit" if inherit else "redraw",
                    len(result["surviving_worlds"]),
                    result["means"]["drift_reduction"],
                    result["means"]["home_difference"],
                    flush=True,
                )
                runs.append(
                    {"seed": seed, "motor": motor, "inherit": inherit, **result}
                )
    return {
        "ecology": asdict(cfg),
        "garden": asdict(GARDEN),
        "trait": asdict(TRAIT),
        "device": device,
        "torch": str(torch.__version__),
        "worlds": worlds,
        "runs": runs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policies", type=Path, default=POLICIES)
    p.add_argument("--out", type=Path, default=Path("runs/inheritance.json"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=96)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--steps", type=int, default=ECOLOGY.steps)
    p.add_argument("--regrowth", type=float, default=ECOLOGY.regrowth)
    args = p.parse_args()
    torch.set_num_threads(2)
    data = study(
        args.policies,
        args.device,
        seeds=args.seeds,
        worlds=args.worlds,
        cfg=replace(ECOLOGY, steps=args.steps, regrowth=args.regrowth),
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
