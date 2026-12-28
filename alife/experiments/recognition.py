"""Selection on a sensory memory offset under shared, renewable resources."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
from torch import nn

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


def genotype(pop):
    return torch.stack([pop.genes[k] for k in LOCI], -1)


def census(pop):
    size = pop.size
    total = genotype(pop).double().sum(1)
    return total / size.clamp_min(1).unsqueeze(-1)


def decompose(before, after, record):
    """Split a generation-overlap change into parental, mortality, and mutation terms.

    After extinction the mean is undefined. Set all increments to zero for
    that step and later. Keep extinction and the last occupied state separately.
    """
    prior = genotype(before).double()
    new = genotype(after).double()
    centered = prior - census(before).unsqueeze(1)
    parent = (centered * record.reproduced.unsqueeze(-1)).sum(1)
    deaths = -(centered * record.died.unsqueeze(-1)).sum(1)
    mutation = (
        new * record.newborn.unsqueeze(-1) - prior * record.reproduced.unsqueeze(-1)
    ).sum(1)
    n = after.size[:, None, None]
    parts = torch.stack([parent, deaths, mutation], -1)
    return (parts / n.clamp_min(1)) * (n > 0)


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
    state = sim.start(cfg.worlds, seed=cfg.seed)
    pop = state.groups[GROUP]
    genes = genotype(pop)
    last = pop.alive
    date = torch.zeros(cfg.worlds, dtype=torch.long)
    change = torch.zeros(cfg.worlds, 2, 3, dtype=torch.float64)
    births = torch.zeros_like(date)
    deaths = torch.zeros_like(date)

    def row():
        return {
            "tick": state.tick,
            "size": pop.size.tolist(),
            "births": births.tolist(),
            "deaths": deaths.tolist(),
            "generation": pop.generation.sum(1).tolist(),
            "traits": genotype(pop).double().sum(1).tolist(),
        }

    history = [row()]
    for tick in range(1, cfg.ticks + 1):
        step = sim(state)
        state = step.state
        record = step.records[GROUP]
        prior = pop
        pop = state.groups[GROUP]
        change += decompose(prior, pop, record)
        births += record.reproduced.sum(1)
        deaths += record.died.sum(1)
        occupied = pop.alive.any(1)
        date = torch.where(occupied, tick, date)
        last = torch.where(occupied[:, None], pop.alive, last)
        genes = torch.where(occupied[:, None, None], genotype(pop), genes)
        if tick % INTERVAL == 0 or tick == cfg.ticks:
            history.append(row())

    return {
        "setting": asdict(setting),
        "ecology": asdict(cfg),
        "history": history,
        "last": {
            "tick": date.tolist(),
            "alive": last.tolist(),
            "values": genes.tolist(),
        },
        "change": change.tolist(),
    }


def recover(data, cfg):
    archive = data["last"]
    day = torch.tensor(archive["tick"])
    live = torch.tensor(archive["alive"])
    genes = torch.tensor(archive["values"], dtype=torch.float64)
    if (
        day.shape != (cfg.worlds,)
        or day.dtype != torch.long
        or day.min() < 0
        or day.max() > cfg.ticks
        or live.dtype != torch.bool
        or live.shape != (cfg.worlds, cfg.slots)
        or not live.any(1).all()
        or genes.shape != (cfg.worlds, cfg.slots, 2)
        or not genes.isfinite().all()
        or genes.min() < 0
        or genes.max() > LIMIT
        or genes[~live].any()
    ):
        raise ValueError("Invalid last occupied cohort")
    return day, live, genes


def validate(data, setting, base):
    cfg = setting.ecology(base)
    if data["setting"] != asdict(setting) or data["ecology"] != asdict(cfg):
        raise ValueError("Wrong physical conditions")
    day, live, genes = recover(data, cfg)
    rows = data["history"]
    ticks = list(range(0, cfg.ticks, INTERVAL)) + [cfg.ticks]
    if [r["tick"] for r in rows] != ticks:
        raise ValueError("Incomplete history")
    # The embodied loci are float32. Sum the actual representable midpoint
    # values for capacities whose quantile spacing is not a power of two.
    initial = (
        ((torch.arange(cfg.slots, dtype=torch.float32) + 0.5) * (LIMIT / cfg.slots))
        .double()
        .sum()
    )
    prior = torch.zeros(2, cfg.worlds, dtype=torch.long)
    for tick, row in zip(ticks, rows, strict=True):
        counts = torch.tensor(
            [row[k] for k in ("size", "generation", "births", "deaths")]
        )
        if (
            counts.dtype != torch.long
            or counts.shape != (4, cfg.worlds)
            or counts.min() < 0
        ):
            raise ValueError("Invalid demographic count")
        n, g, b, d = counts
        v = torch.tensor(row["traits"], dtype=torch.float64)
        if (
            v.shape != (cfg.worlds, 2)
            or not v.isfinite().all()
            or v.min() < 0
            or (v > LIMIT * n[:, None]).any()
            or (b < prior[0]).any()
            or (d < prior[1]).any()
            or (g > tick * n).any()
            or (n > cfg.slots).any()
            or not n.eq(cfg.slots + b - d).all()
            or not torch.equal(n > 0, day >= tick)
        ):
            raise ValueError("Census, extinction time or gene totals disagree")
        if tick == 0 and (b.any() or d.any() or not v.eq(initial).all()):
            raise ValueError("Wrong founder distribution")
        mask = day == tick
        if not torch.equal(n[mask], live[mask].sum(1)) or not torch.equal(
            v[mask], genes[mask].sum(1)
        ):
            raise ValueError("Last cohort differs from census")
        prior = counts[2:]
    change = torch.tensor(data["change"], dtype=torch.float64)
    avg = genes.sum(1) / live.sum(1)[:, None]
    if change.shape != (cfg.worlds, 2, 3) or not torch.allclose(
        avg, initial / cfg.slots + change.sum(-1), atol=1e-8, rtol=0
    ):
        raise ValueError("Birth, mortality and mutation terms do not explain change")
    ok = day == cfg.ticks

    def mean(x):
        return float(x.double().mean())

    return {
        "survival": mean(ok),
        "time": mean((day + 1).clamp_max(cfg.ticks)),
        "count": mean(n),
        "archive_tick": mean(day),
        "archive_size": mean(live.sum(1)),
        "births": mean(b),
        "deaths": mean(d),
        "generation": float(g.sum().double() / n.sum()) if ok.any() else None,
        "offset": mean(avg[:, 0]),
        "marker": mean(avg[:, 1]),
        "living_offset": mean(avg[ok, 0]) if ok.any() else None,
        "components": change.mean(0).tolist(),
    }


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
