"""Select steering by time alive under capture, starvation or both."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.core import Engine, Organism, RandomStream
from alife.experiments import grazing as g
from alife.experiments import hunt as h
from alife.experiments.archive import load, save
from alife.experiments.collective import CohortGenome, survival
from alife.habitats.foraging import Foraging, Risks
from alife.habitats.grazing import Grazer, SurfaceArray
from alife.habitats.predation import hunter_body
from alife.habitats.pursuit import HeadingBody
from alife.learning.evolution import Distribution
from alife.neural.steering import AngularPolicy
from alife.spatial import circle
from alife.spatial.sensors import Panorama

SEEDS = tuple(range(175101, 175109))
SOURCE = Path("results/hunt/policies")
SEARCH = g.SEARCH
ARENA = replace(h.habitat("short"), projection_steps=8)
RISKS = {
    "both": Risks(),
    "capture": Risks(starvation=False),
    "starve": Risks(capture=False),
    "occluded": Risks(),
}
COLUMNS = ("mean_survival", "best_survival", "sd_survival", "mean_scale")


def opponent(seed, source=SOURCE, *, reach="short"):
    trial = h.SEEDS[SEEDS.index(seed)]
    record = load(h.path_for(source, reach, trial, "hunter"))
    return h.validate(record, h.SEARCH, h.habitat(reach), trial, "hunter")


def build(
    cohort,
    hunter,
    *,
    arena=ARENA,
    ground=g.GROUND,
    cover=g.LAYER,
    risks=RISKS["both"],
    hidden=5,
    replicas=None,
    eye="intact",
    contact=True,
):
    policy = g.policy(arena, hidden)
    predator = AngularPolicy(arena.rays)
    if (
        cohort.ndim != 2
        or not len(cohort)
        or cohort.shape[1] != policy.dimensions
        or hunter.ndim != 2
        or not len(hunter)
        or hunter.shape[1] != predator.dimensions
        or hunter.device != cohort.device
    ):
        raise ValueError(
            "Use complete steering networks for both bodies on the same device"
        )
    groups = {
        "cohort": Organism(
            arena.count,
            SurfaceArray(arena, ground, eye=eye, contact=contact),
            policy,
            Grazer(arena, ground),
            CohortGenome(cohort),
        ),
        "hunter": Organism(
            1,
            Panorama(arena.box, circle(arena.rays), arena.detection),
            predator,
            HeadingBody(hunter_body(arena), material=0.86),
            CohortGenome(hunter),
        ),
    }
    world = Foraging(arena, ground, cover, risks, replicas=replicas)
    return Engine(world, groups).to(cohort.device)


def conditions(key):
    return {"risks": RISKS[key], "eye": "occluded" if key == "occluded" else "intact"}


def settings(seed, key, target, search=SEARCH):
    option = conditions(key)
    return {
        "search": asdict(search),
        "seed": seed,
        "regime": key,
        "arena": asdict(ARENA),
        "ground": asdict(g.GROUND),
        "cover": asdict(g.LAYER),
        "risks": asdict(option["risks"]),
        "eye": option["eye"],
        "hunter": target.tolist(),
    }


@torch.inference_mode()
def optimize(seed, key, target, device="cpu", *, search=SEARCH, graph=False, every=10):
    width = g.policy(ARENA, search.hidden).dimensions
    dist = Distribution.start(width, search.spread, device)
    weights = torch.zeros(search.candidates, width, device=device)
    n = search.candidates * search.replicates
    sim = build(
        weights,
        target[None].to(device),
        hidden=search.hidden,
        replicas=search.replicates,
        **conditions(key),
    )
    if graph:
        from alife.experiments.hunt_graph import Capture

        evaluate = Capture(sim, n)
    else:

        def evaluate(start, steps):
            return survival(sim, start, n, steps)

    trace = []
    start = monotonic()
    for step in range(search.generations):
        rng = RandomStream(seed, device, "search", str(step))
        weights.copy_(dist.sample(search.candidates, rng.fork("mutation")))
        x = evaluate(10000 * seed + step, search.steps)
        fitness = x.reshape(search.candidates, search.replicates).mean(-1)
        dist = dist.select(
            weights, fitness, search.elite, rate=search.rate, floor=search.floor
        )
        trace.append(
            torch.stack(
                [fitness.mean(), fitness.max(), fitness.std(), dist.scale.mean()]
            )
        )
        if (step + 1) % every == 0 or step + 1 == search.generations:
            print(
                seed,
                key,
                step + 1,
                *(round(v, 5) for v in trace[-1].tolist()),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    return {
        "settings": settings(seed, key, target, search),
        "columns": list(COLUMNS),
        "weights": dist.center.tolist(),
        "scale": dist.scale.tolist(),
        "trace": torch.stack(trace).tolist(),
        "graph": graph,
        "device": str(device),
        "torch": str(torch.__version__),
    }


def validate(data, seed, key, target, search=SEARCH):
    w = torch.tensor(data["weights"])
    scale = torch.tensor(data["scale"])
    trace = torch.tensor(data["trace"])
    if (
        data["settings"] != settings(seed, key, target, search)
        or data["columns"] != list(COLUMNS)
        or w.shape != (g.policy(ARENA, search.hidden).dimensions,)
        or w.shape != scale.shape
        or trace.shape != (search.generations, len(COLUMNS))
        or any(not x.isfinite().all() for x in (w, scale, trace))
        or scale.min() < search.floor - 1e-7
        or trace.min() < 0
        or trace[:, :2].max() > 1.000001
        or (trace[:, 0] > trace[:, 1] + 1e-6).any()
        or not torch.isclose(scale.mean(), trace[-1, -1])
    ):
        raise ValueError("Changed search, pursuit or weights")
    return w


def study(
    out,
    device="cpu",
    *,
    source=SOURCE,
    seeds=SEEDS,
    regimes=tuple(RISKS),
    search=SEARCH,
    resume=False,
    audit=False,
    graph=False,
    reproduce=False,
):
    if (
        not seeds
        or not regimes
        or len(set(seeds)) != len(seeds)
        or len(set(regimes)) != len(regimes)
        or set(seeds) - set(SEEDS)
        or set(regimes) - set(RISKS)
        or sum((resume, reproduce, audit)) > 1
    ):
        raise ValueError("Choose distinct training seeds, risks and a single run mode")
    for seed in seeds:
        target = opponent(seed, source)
        for key in regimes:
            path = out / f"{key}-{seed}.json"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                data = load(path)
                validate(data, seed, key, target, search)
            if not reuse or reproduce:
                current = optimize(
                    seed, key, target, device, search=search, graph=graph
                )
                validate(current, seed, key, target, search)
                if reproduce and any(
                    current[k] != data[k] for k in ("weights", "scale", "trace")
                ):
                    raise ValueError("Different search trajectory")
                if not reuse:
                    save(path, current)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/pressures"))
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--regimes", nargs="+", choices=RISKS, default=tuple(RISKS))
    p.add_argument("--graph", action="store_true")
    mode = p.add_mutually_exclusive_group()
    for name in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + name, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
