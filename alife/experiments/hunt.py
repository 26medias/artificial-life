"""Fit local optical controllers on both sides of a pursuit by survival alone."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.core import Engine, Organism, RandomStream
from alife.experiments.archive import load, save
from alife.experiments.collective import CohortGenome, Search, survival
from alife.habitats.predation import Predation, hunter_body
from alife.habitats.pursuit import AngularEye, Arena, HeadingBody
from alife.learning.evolution import Distribution
from alife.neural.steering import AngularPolicy
from alife.spatial import circle
from alife.spatial.sensors import Panorama

SEEDS = (147011, 147023, 147031, 147047, 147053, 147071, 147083, 147097)
REACH = {"short": 0.55, "long": 1.65}
SEARCH = Search(replicates=8)
ROLES = ("hunter", "intact", "occluded")


def habitat(reach):
    return Arena(detection=REACH[reach], projection_steps=4)


def build(arena, cohort, hunter, *, hidden=5, eye="intact", replicas=None, world=None):
    """Each row controls one or more complete groups in the batch."""
    large = hunter_body(arena)
    size = AngularPolicy(arena.rays, hidden).dimensions
    if (
        any(x.ndim != 2 or x.shape[1] != size or not len(x) for x in (cohort, hunter))
        or cohort.device != hunter.device
    ):
        raise ValueError("Each side needs complete steering weights on one device")
    groups = {
        "cohort": Organism(
            arena.count,
            AngularEye(arena, eye),
            AngularPolicy(arena.rays, hidden),
            HeadingBody(arena),
            CohortGenome(cohort),
        ),
        "hunter": Organism(
            1,
            Panorama(arena.box, circle(arena.rays), arena.detection),
            AngularPolicy(arena.rays, hidden),
            HeadingBody(large, material=0.86),
            CohortGenome(hunter),
        ),
    }
    if world is None:
        world = Predation(arena, replicas=replicas)
    return Engine(world, groups).to(cohort.device)


def start_search(cfg, arena, device):
    width = AngularPolicy(arena.rays, cfg.hidden).dimensions
    return Distribution.start(width, cfg.spread, device)


def objective(seed, role):
    if role not in ROLES:
        raise ValueError("Unknown search role")
    # Pair the two cohort searches while reserving fresh draws for the hunter.
    return 2 * seed + int(role != "hunter")


def name(reach, seed):
    return f"{reach}-{seed}.json"


def path_for(out, reach, seed, role):
    return out / role / name(reach, seed)


@torch.inference_mode()
def optimize(cfg, arena, seed, device, role, target=None, *, graph=False, every=20):
    source = objective(seed, role)
    hunting = role == "hunter"
    if hunting != (target is None):
        raise ValueError("Only a cohort search needs a specific pursuer")
    dist = start_search(cfg, arena, device)
    width = len(dist.center)
    n = cfg.candidates * cfg.replicates
    weights = torch.zeros(cfg.candidates, width, device=device)
    if hunting:
        cohort = torch.zeros(n, width, device=device)
        hunter = weights
    else:
        cohort = weights
        hunter = target.to(device).reshape(1, width)
    eye = "intact" if hunting else role
    sim = build(
        arena, cohort, hunter, hidden=cfg.hidden, eye=eye, replicas=cfg.replicates
    )
    if graph:
        from alife.experiments.hunt_graph import Capture

        evaluate = Capture(sim, n)
    else:

        def evaluate(start, steps):
            return survival(sim, start, n, steps)

    trace = []
    clock = monotonic()
    for step in range(cfg.generations):
        stream = RandomStream(source, device, "search", str(step))
        x = dist.sample(cfg.candidates, stream.fork("mutation"))
        weights.copy_(x)
        if hunting:
            opponents = cfg.spread * stream.fork("opponent").normal(
                cfg.replicates, width
            )
            cohort.copy_(opponents.repeat(cfg.candidates, 1))
        time_alive = evaluate(source * 10000 + step, cfg.steps)
        means = time_alive.view(cfg.candidates, cfg.replicates).mean(1)
        rank = -means if hunting else means
        dist = dist.select(x, rank, cfg.elite, rate=cfg.rate, floor=cfg.floor)
        best = means.min() if hunting else means.max()
        trace.append(torch.stack([means.mean(), best, means.std(), dist.scale.mean()]))
        if (step + 1) % every == 0 or step + 1 == cfg.generations:
            print(
                seed,
                arena.detection,
                role,
                step + 1,
                "mean, best, sd, scale",
                *(round(v, 5) for v in trace[-1].tolist()),
                "seconds",
                round(monotonic() - clock, 2),
                flush=True,
            )
    return {
        "seed": seed,
        "search": asdict(cfg),
        "arena": asdict(arena),
        "role": role,
        "opponent": None if hunting else hunter[0].tolist(),
        "weights": dist.center.tolist(),
        "scale": dist.scale.tolist(),
        "columns": ["mean_survival", "best_survival", "sd_survival", "mean_scale"],
        "trace": torch.stack(trace).tolist(),
        "device": str(device),
        "torch": str(torch.__version__),
        "graph": graph,
    }


def validate(record, cfg, arena, seed, role, target=None):
    base = start_search(cfg, arena, "cpu")
    history = torch.tensor(record["trace"])
    w = torch.tensor(record["weights"], dtype=torch.float32)
    scale = torch.tensor(record["scale"])
    if (
        record["role"] != role
        or record["arena"] != asdict(arena)
        or record["search"] != asdict(cfg)
        or record["seed"] != seed
        or role not in ROLES
        or (role == "hunter") != (target is None)
        or record["opponent"] != (None if target is None else target.tolist())
        or record["columns"]
        != ["mean_survival", "best_survival", "sd_survival", "mean_scale"]
        or w.shape != base.center.shape
        or scale.shape != w.shape
        or history.shape != (cfg.generations, 4)
        or not all(x.isfinite().all() for x in (w, scale, history))
        or scale.min() < cfg.floor - 1e-7
        or not torch.isclose(scale.mean(), history[-1, 3])
        or history[:, :2].min() < 0
        or history[:, :2].max() > 1.000001
        or history[:, 2:].min() < 0
    ):
        raise ValueError("Invalid search settings, weights or history")
    gap = history[:, 0] - history[:, 1]
    if (gap if role == "hunter" else -gap).min() < -1e-6:
        raise ValueError("Best score is worse than average")
    return w


def read(out, reach, seed, *, cfg=SEARCH):
    policies = {}
    for role in ROLES:
        record = load(path_for(out, reach, seed, role))
        policies[role] = validate(
            record, cfg, habitat(reach), seed, role, policies.get("hunter")
        )
    return policies


def study(
    out,
    device,
    *,
    reaches=tuple(REACH),
    seeds=SEEDS,
    cfg=SEARCH,
    graph=False,
    resume=False,
    audit=False,
):
    for seed in seeds:
        for reach in reaches:
            arena = habitat(reach)
            target = None
            for role in ROLES:
                path = path_for(out, reach, seed, role)
                cached = audit or (resume and path.exists())
                if cached:
                    record = load(path)
                else:
                    record = optimize(
                        cfg, arena, seed, device, role, target, graph=graph
                    )
                weights = validate(record, cfg, arena, seed, role, target)
                if not cached:
                    save(path, record)
                if role == "hunter":
                    target = weights


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/hunt"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--reaches", choices=tuple(REACH), nargs="+", default=tuple(REACH))
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--generations", type=int, default=SEARCH.generations)
    args = vars(p.parse_args())
    study(cfg=replace(SEARCH, generations=args.pop("generations")), **args)
