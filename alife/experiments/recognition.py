"""Selection on a sensory memory offset under shared, renewable resources."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from alife.analysis import cohorts
from alife.core import Controller, Engine, Genome, Organism, Trait
from alife.experiments import appraisal
from alife.experiments.archive import load, save
from alife.experiments.foraging import GROUP
from alife.habitats.regions import Deposits, Turnover, anatomy
from alife.habitats.resource import Budget

LOCI = ("offset", "marker")
LIMIT = 1.25


@dataclass(frozen=True)
class Ecology:
    worlds: int = 64
    slots: int = 16
    ticks: int = 640
    initial: float = 5.0
    maintenance: float = 0.07
    movement: float = 0.03
    regrowth: float = 0.24
    dispersal: float = 1.4
    mature: int = 12
    lifespan: int = 96
    capacity: float = 9.0
    birth_at: float = 7.0
    transfer: float = 3.5
    mutation: float = 0.05
    switch: float = 0.075
    reliability: float = 0.85
    seed: int = 113011

    def __post_init__(self):
        if (
            min(self.worlds, self.slots, self.ticks) < 1
            or min(self.maintenance, self.movement, self.dispersal, self.mutation) < 0
        ):
            raise ValueError("Invalid demographic parameters")
        self.budget()

    def budget(self):
        return Budget(
            founder_energy=self.initial,
            capacity=self.capacity,
            mature=self.mature,
            lifespan=self.lifespan,
            birth_at=self.birth_at,
            transfer=self.transfer,
        )


class OffsetGenome(Genome):
    """Start both loci at the same quantiles in independent permutations."""

    def __init__(self, mutation):
        trait = Trait(LIMIT / 2, mutation=mutation, low=0.0, high=LIMIT)
        super().__init__(offset=trait, marker=trait)

    def founders(self, layout, rng):
        result = {}
        for name in LOCI:
            order = rng.fork(name).uniform(*layout.shape).argsort(-1)
            result[name] = (order.to(layout.dtype) + 0.5) * (LIMIT / layout.slots)
        return result


class Recognition(Controller):
    """A heritable shift of the key origin. Private memory is still personal."""

    def __init__(self, model, *, express=True):
        super().__init__()
        if model.address_encoder is not None:
            raise ValueError("Start from one common sensory map")
        self.brain = deepcopy(model)
        self.brain.address_encoder = nn.Sequential(deepcopy(model.codec[0]), nn.Tanh())
        # The inherited phenotype is constant throughout a life. Evolutionary
        # runs freeze all shared neural weights, including the reference point.
        self.brain.requires_grad_(False)
        self.register_buffer("origin", model.codec[0].bias.detach().tanh().clone())
        self.express = express

    def initial(self, layout, genes):
        return self.brain.initial(layout, genes)

    def forward(self, observations, memory, genes, rng):
        x = observations["sites"]
        g = genes["offset"]
        if not self.express:
            g = torch.full_like(g, LIMIT / 2)
        draw = rng.uniform(*x.shape[:2], dtype=x.dtype)
        return self.brain.step(
            observations,
            memory,
            draw=draw,
            address_shift=(g - 1).unsqueeze(-1) * self.origin,
        )


def build(
    model, kind, rate, cfg, *, express=True, genome=None, debug=False, reproduce=True
):
    field = Deposits(reliable=cfg.reliability, track_chance=True)
    world, sensor, body = anatomy(
        kind,
        {GROUP: cfg.slots},
        replace(cfg.budget(), reproduce=reproduce),
        field=field,
        maintenance=cfg.maintenance,
        movement=cfg.movement,
        regrowth=cfg.regrowth,
        dispersal=cfg.dispersal,
    )
    system = Organism(
        cfg.slots,
        sensor,
        Recognition(model, express=express),
        body,
        genome if genome is not None else OffsetGenome(cfg.mutation),
    )
    return Engine(
        Turnover(world, rate=rate, switch=cfg.switch), {GROUP: system}, debug=debug
    )


def census(pop):
    total = cohorts.values(pop, LOCI).double().sum(1)
    return total / pop.size.clamp_min(1).unsqueeze(-1)


def decompose(before, after, record):
    return cohorts.decompose(before, after, record, LOCI)


@torch.inference_mode()
def pilot(model, kind, rate, cfg, *, express=True, debug=False):
    sim = build(model, kind, rate, cfg, express=express, debug=debug)
    state = sim.start(cfg.worlds, seed=cfg.seed)
    start = census(state.groups[GROUP])
    total = torch.zeros(cfg.worlds, 2, 3, dtype=torch.float64)
    births = 0
    last = start.clone()
    for _ in range(cfg.ticks):
        step = sim(state)
        before = state.groups[GROUP]
        state = step.state
        pop = state.groups[GROUP]
        record = step.records[GROUP]
        total += decompose(before, pop, record)
        last = torch.where(pop.size[:, None] > 0, census(pop), last)
        births += int(record.newborn.sum())
    torch.testing.assert_close(last, start + total.sum(-1), atol=1e-8, rtol=0)
    return {
        "surviving": int((pop.size > 0).sum()),
        "count": float(pop.size.float().mean()),
        "generation": float(pop.generation.sum() / pop.alive.sum().clamp_min(1)),
        "births": births / cfg.worlds,
        "offset": float(last[:, 0].mean()),
        "neutral": float(last[:, 1].mean()),
        "born": float(total[:, 0, 0].mean()),
        "death": float(total[:, 0, 1].mean()),
        "mutation": float(total[:, 0, 2].mean()),
    }


SEEDS = dict(
    zip(
        appraisal.SEEDS[1:],
        (113101, 113117, 113129, 113143, 113153, 113167, 113179),
        strict=True,
    )
)
COSTS = {"low": (0.01, 0.0), "medium": (0.025, 0.015), "high": (0.07, 0.03)}
RATES = (0.0, 0.1, 0.25, 0.5, 1.0)
INTERVAL = 64


@dataclass(frozen=True)
class Setting:
    kind: str
    cost: str
    replacement: float
    express: bool = True

    @property
    def name(self):
        suffix = "" if self.express else "-silent"
        return f"{self.kind}-{self.cost}-{self.replacement:g}{suffix}"

    def ecology(self, base):
        m, w = COSTS[self.cost]
        return replace(base, maintenance=m, movement=w)


def settings():
    for price in ("low", "high"):
        for rate in RATES:
            yield Setting("walker", price, rate)
        for rate in (0.0, 1.0):
            yield Setting("walker", price, rate, False)
    for rate in (0.0, 1.0):
        yield Setting("walker", "medium", rate)
        for kind in ("rooted", "graph"):
            yield Setting(kind, "low", rate)


@torch.inference_mode()
def population(model, setting, base):
    """Archive even empty worlds, with a separate date for their last occupied state."""
    cfg = setting.ecology(base)
    sim = build(model, setting.kind, setting.replacement, cfg, express=setting.express)
    return {
        "setting": asdict(setting),
        "ecology": asdict(cfg),
        **cohorts.follow(
            sim,
            GROUP,
            LOCI,
            worlds=cfg.worlds,
            seed=cfg.seed,
            ticks=cfg.ticks,
            interval=INTERVAL,
        ),
    }


def bounds(cfg):
    return {
        "worlds": cfg.worlds,
        "slots": cfg.slots,
        "ticks": cfg.ticks,
        "low": [0.0] * len(LOCI),
        "high": [LIMIT] * len(LOCI),
    }


def recover(data, cfg):
    return cohorts.recover(data, **bounds(cfg))


def validate(data, setting, base):
    cfg = setting.ecology(base)
    if data["setting"] != asdict(setting) or data["ecology"] != asdict(cfg):
        raise ValueError("Wrong physical conditions")
    # Sum the representable float32 founder midpoints in double precision.
    initial = (
        ((torch.arange(cfg.slots, dtype=torch.float32) + 0.5) * (LIMIT / cfg.slots))
        .double()
        .sum()
    )
    result = cohorts.verify(
        data, **bounds(cfg), interval=INTERVAL, initial=initial.repeat(len(LOCI))
    )
    summary = result.summary(LOCI)
    del summary["living_marker"]  # preserve the published study's schema
    return summary


def save_run(model, seed, setting, base, out, *, resume):
    folder = out / str(seed)
    path = folder / f"{setting.name}.json.gz"
    cached = resume and path.exists()
    if cached:
        item = load(path)
    else:
        item = {
            "policy": seed,
            "torch": str(torch.__version__),
            **population(model, setting, base),
        }
    if item["policy"] != seed:
        raise ValueError("Wrong policy")
    summary = validate(item, setting, base)
    if not cached:
        save(path, item)
    return summary


def controller(root, seed):
    model, info = appraisal.read(root / f"fixed-{seed}.json.gz")
    if (info["mode"], info["seed"], info["fit"]) != (
        "fixed",
        seed,
        asdict(appraisal.Fit()),
    ):
        raise ValueError("Wrong training record")
    return model


def study(root, out, seeds, *, resume=False):
    start = monotonic()
    for seed in seeds:
        brain = controller(root, seed)
        base = Ecology(seed=SEEDS[seed])
        for case in settings():
            stats = save_run(brain, seed, case, base, out, resume=resume)
            print(
                seed,
                case.name,
                *[
                    round(stats[k], 4)
                    for k in ("survival", "offset", "marker", "births")
                ],
                "s",
                round(monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/appraisal/policies"))
    p.add_argument("--out", type=Path, default=Path("runs/recognition"))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=tuple(SEEDS))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out, args.seeds, resume=args.resume)
