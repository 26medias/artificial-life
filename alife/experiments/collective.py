"""Select neural steering weights for time survived under pursuit."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from alife.core import Engine, Genome, Organism, RandomStream
from alife.habitats.pursuit import AngularEye, Arena, HeadingBody, Pursuit
from alife.learning.evolution import Distribution
from alife.neural.steering import AngularPolicy

SEEDS = (3001, 3011, 3023, 3037, 3041)
PRESSURES = {"direct": 0.0, "interference": 1.0}
EYES = ("intact", "transparent", "occluded")


@dataclass(frozen=True)
class Search:
    generations: int = 80
    candidates: int = 96
    elite: int = 16
    replicates: int = 6
    steps: int = 128
    hidden: int = 5
    spread: float = 0.55
    rate: float = 0.35
    floor: float = 0.09

    def __post_init__(self):
        if min(self.generations, self.replicates, self.steps, self.hidden) < 1:
            raise ValueError("Invalid search size")
        if not 2 <= self.elite < self.candidates:
            raise ValueError("Need at least two elites and one excluded candidate")


class CohortGenome(Genome):
    """Each candidate controls all bodies in several independent group trials."""

    def __init__(self, weights: Tensor):
        super().__init__()
        self.register_buffer("weights", weights)

    def founders(self, layout, rng):
        n = len(self.weights)
        if layout.worlds % n:
            raise ValueError("Assign the same number of worlds to each candidate")
        common = self.weights.repeat_interleave(layout.worlds // n, dim=0)
        return {"steering": common[:, None, :].expand(-1, layout.slots, -1)}


def simulation(arena, weights, hidden=5, *, replicates=None, eye="intact"):
    policy = AngularPolicy(arena.rays, hidden)
    if weights.ndim != 2 or weights.shape[-1] != policy.dimensions:
        raise ValueError("A candidate must supply all neural parameters")
    body = HeadingBody(arena)
    sensor = AngularEye(arena, eye)
    agents = Organism(arena.count, sensor, policy, body, CohortGenome(weights))
    return Engine(Pursuit(arena, replicas=replicates), {"cohort": agents}).to(
        weights.device
    )


@torch.no_grad()
def survival(sim, seed, worlds, steps):
    """Only realized time alive enters fitness. A capture removes a slot."""
    cfg = sim.habitat.cfg
    if not (cfg.threat and cfg.lethal):
        raise ValueError("Selection needs actual mortality")
    state = sim.start(worlds, seed=seed)
    counts = []
    for _ in range(steps):
        state = sim(state).state
        counts.append(state.groups["cohort"].size)
    return torch.stack(counts).float().mean(0) / cfg.count


@torch.no_grad()
def evolve(cfg, arena, seed, device, *, eye="intact", report_every=10):
    shape = AngularPolicy(arena.rays, cfg.hidden).dimensions
    dist = Distribution.start(shape, cfg.spread, device)
    weights = torch.empty(cfg.candidates, shape, device=device)
    sim = simulation(arena, weights, cfg.hidden, replicates=cfg.replicates, eye=eye)
    history = []
    t0 = time.perf_counter()
    for i in range(cfg.generations):
        stream = RandomStream(seed, device, "search", str(i))
        x = dist.sample(cfg.candidates, stream.fork("mutation"))
        weights.copy_(x)
        scores = survival(
            sim, seed * 10000 + i, cfg.candidates * cfg.replicates, cfg.steps
        )
        fitness = scores.view(cfg.candidates, cfg.replicates).mean(1)
        dist = dist.select(x, fitness, cfg.elite, rate=cfg.rate, floor=cfg.floor)
        history.append(
            torch.stack(
                [fitness.mean(), fitness.max(), fitness.std(), dist.scale.mean()]
            )
        )
        if (i + 1) % report_every == 0 or i + 1 == cfg.generations:
            row = [round(v, 4) for v in history[-1].tolist()]
            print(
                seed,
                arena.interference,
                eye,
                i + 1,
                row,
                round(time.perf_counter() - t0, 2),
                flush=True,
            )
    trace = torch.stack(history).cpu()
    if not torch.isfinite(trace).all():
        raise FloatingPointError("Invalid search statistics")
    return {
        "seed": seed,
        "search": asdict(cfg),
        "arena": asdict(arena),
        "eye": eye,
        "weights": dist.center.tolist(),
        "scale": dist.scale.tolist(),
        "columns": ["mean_survival", "best_survival", "sd_survival", "mean_scale"],
        "trace": trace.tolist(),
        "device": device,
        "torch": str(torch.__version__),
    }


def read(path: Path):
    data = json.loads(path.read_text())
    return (
        Arena(**data["arena"]),
        Search(**data["search"]),
        torch.tensor(data["weights"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("runs/collective"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument(
        "--pressures", nargs="+", choices=tuple(PRESSURES), default=tuple(PRESSURES)
    )
    p.add_argument("--eyes", nargs="+", choices=EYES, default=("intact",))
    for key in ("generations", "candidates", "elite", "replicates", "steps", "hidden"):
        p.add_argument("--" + key, type=int, default=getattr(Search, key))
    args = p.parse_args()
    torch.set_num_threads(2)
    cfg = Search(
        **{k: v for k, v in vars(args).items() if k in Search.__dataclass_fields__}
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for name in args.pressures:
            arena = replace(Arena(), interference=PRESSURES[name])
            for eye in args.eyes:
                result = evolve(cfg, arena, seed, args.device, eye=eye)
                filename = args.out / f"{name}-{eye}-{seed}.json"
                filename.write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n"
                )


if __name__ == "__main__":
    main()
