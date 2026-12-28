"""Evolve angular steering from pressure and depletion in a uniform habitat."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.core import Engine, FounderGenome, Genome, Organism, RandomStream
from alife.experiments.archive import load, save
from alife.experiments.collective import CohortGenome, Search
from alife.habitats.grazing import Grazer, Grazing, Ground, SurfaceArray
from alife.habitats.pursuit import Arena
from alife.learning.evolution import Distribution
from alife.neural.steering import AngularPolicy
from alife.spatial.cover import Cover

ARENA = Arena(threat=False, projection_steps=8)
GROUND = Ground()
LAYER = Cover()
BARE = replace(LAYER, initial=1.0, closure=0.0)
SEARCH = Search(replicates=8, steps=192)
SEEDS = (149021, 149033, 149047, 149057, 149069, 149083, 149101, 149113)
REGIMES = ("survival", "ground", "vision", "intake", "bare")


def policy(arena=ARENA, hidden=5):
    return AngularPolicy(arena.rays, hidden=hidden, samples=2)


def steering_genome(weights, slots, dimensions):
    """Share a policy within a group or assign a measured one to each slot."""
    if weights.ndim == 2 and len(weights) and weights.shape[1] == dimensions:
        return CohortGenome(weights)
    if weights.ndim == 3 and len(weights) and weights.shape[1:] == (slots, dimensions):
        return FounderGenome(Genome(), {"steering": weights})
    raise ValueError("One complete steering network per group or per individual")


def build(
    weights,
    *,
    arena=ARENA,
    ground=GROUND,
    cover=LAYER,
    hidden=5,
    replicas=None,
    eye="intact",
    contact=True,
):
    controller = policy(arena, hidden)
    organism = Organism(
        arena.count,
        SurfaceArray(arena, ground, eye=eye, contact=contact),
        controller,
        Grazer(arena, ground),
        steering_genome(weights, arena.count, controller.dimensions),
    )
    return Engine(
        Grazing(arena, ground, cover, replicas=replicas), {"cohort": organism}
    ).to(weights.device)


def conditions(regime):
    if regime not in REGIMES:
        raise ValueError("Unknown selection regime")
    return {
        "arena": replace(ARENA, lethal=regime not in ("intake", "bare")),
        "eye": "occluded" if regime == "ground" else "intact",
        "contact": regime != "vision",
        "cover": BARE if regime == "bare" else LAYER,
    }


def settings(cfg, regime, seed):
    options = conditions(regime)
    return {
        "cfg": asdict(cfg),
        "seed": seed,
        "regime": regime,
        "cover": asdict(options.pop("cover")),
        "arena": asdict(options.pop("arena")),
        "ground": asdict(GROUND),
        **options,
    }


def path_for(root, regime, seed):
    return root / f"{regime}-{seed}.json"


@torch.inference_mode()
def performance(sim, seed, worlds, steps):
    trial = sim.start(worlds, seed=seed)
    lethal = sim.habitat.cfg.lethal
    outcomes = []
    for _ in range(steps):
        step = sim(trial)
        trial = step.state
        if lethal:
            outcomes.append(trial.groups["cohort"].size)
        else:
            outcomes.append(step.records["cohort"].events["received"].sum(1))
    return torch.stack(outcomes).float().mean(0) / sim.habitat.cfg.count


def validate(raw, cfg, regime, seed):
    w = torch.tensor(raw["weights"])
    scale = torch.tensor(raw["scale"])
    history = torch.tensor(raw["trace"])
    limit = 1.0 if conditions(regime)["arena"].lethal else LAYER.rate
    if (
        raw["settings"] != settings(cfg, regime, seed)
        or w.shape != (policy(hidden=cfg.hidden).dimensions,)
        or scale.shape != w.shape
        or any(not x.isfinite().all() for x in (w, scale, history))
        or scale.min() < cfg.floor - 1e-7
        or history.shape != (cfg.generations, 4)
        or raw["columns"] != ["mean", "best", "sd", "scale"]
        or history.min() < 0
        or history[:, :2].max() > limit + 1e-6
        or (history[:, 0] > history[:, 1] + 1e-6).any()
        or not torch.isclose(history[-1, -1], scale.mean())
    ):
        raise ValueError("Incompatible surface, model weights or search history")
    return w


def read(root, seed, cfg=SEARCH):
    return {k: validate(load(path_for(root, k, seed)), cfg, k, seed) for k in REGIMES}


@torch.inference_mode()
def optimize(cfg, regime, seed, device, *, every=20):
    size = policy(hidden=cfg.hidden).dimensions
    dist = Distribution.start(size, cfg.spread, device)
    weights = torch.zeros((cfg.candidates, size), device=device)
    sim = build(
        weights, hidden=cfg.hidden, replicas=cfg.replicates, **conditions(regime)
    )
    history = []
    clock = monotonic()
    for i in range(cfg.generations):
        rng = RandomStream(seed, device, "search", str(i))
        x = dist.sample(cfg.candidates, rng.fork("mutation"))
        weights.copy_(x)
        scores = performance(
            sim, seed * 10000 + i, cfg.replicates * cfg.candidates, cfg.steps
        )
        fitness = scores.view(cfg.candidates, cfg.replicates).mean(1)
        dist = dist.select(x, fitness, cfg.elite, rate=cfg.rate, floor=cfg.floor)
        history.append(
            torch.stack(
                [fitness.mean(), fitness.max(), fitness.std(), dist.scale.mean()]
            )
        )
        if (i + 1) % every == 0 or i + 1 == cfg.generations:
            print(
                seed,
                regime,
                i + 1,
                *(round(x, 5) for x in history[-1].tolist()),
                "seconds",
                round(monotonic() - clock, 2),
                flush=True,
            )
    return {
        "settings": settings(cfg, regime, seed),
        "weights": dist.center.tolist(),
        "scale": dist.scale.tolist(),
        "trace": torch.stack(history).tolist(),
        "columns": ["mean", "best", "sd", "scale"],
        "device": str(device),
        "torch": str(torch.__version__),
    }


def study(
    out, device, *, seeds=SEEDS, regimes=REGIMES, cfg=SEARCH, resume=False, audit=False
):
    for seed in seeds:
        for regime in regimes:
            path = path_for(out, regime, seed)
            cached = audit or (resume and path.exists())
            raw = load(path) if cached else optimize(cfg, regime, seed, device)
            validate(raw, cfg, regime, seed)
            if not cached:
                save(path, raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/grazing"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--regimes", choices=REGIMES, nargs="+", default=REGIMES)
    p.add_argument("--generations", type=int, default=SEARCH.generations)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = vars(p.parse_args())
    study(cfg=replace(SEARCH, generations=args.pop("generations")), **args)
