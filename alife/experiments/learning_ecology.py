"""A heritable timescale for personal motor learning in overlapping generations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import cohorts
from alife.core import Engine, Genome, Organism, Trait
from alife.experiments.archive import load, save
from alife.experiments.motor_learning import GROUP, Habitat, IntakeLearner, Rotated
from alife.habitats.basin import OpenField, Physique, Senses, Surroundings
from alife.habitats.resource import Budget

LOW = 0.98
HIGH = 1.0
MEAN = (LOW + HIGH) / 2
LOCI = ("retention", "marker")
INTERVAL = 192


@dataclass(frozen=True)
class Community:
    worlds: int = 256
    slots: int = 12
    ticks: int = 4608
    seed: int = 117041
    lifetime: int = 384
    jitter: int = 96
    initial: float = 1.65
    limit: float = 4.0
    maturity: int = 36
    birth_at: float = 3.4
    transfer: float = 1.65
    mutation: float = 0.001
    basal: float = 0.020
    growth: float = 0.03
    speed: float = 0.13

    def __post_init__(self):
        if (
            min(self.worlds, self.slots, self.ticks, self.lifetime) < 1
            or not 0 <= self.jitter < self.lifetime
        ):
            raise ValueError("Use positive populations and duration")

    def budget(self):
        return Budget(
            founder_energy=self.initial,
            capacity=self.limit,
            lifespan=self.lifetime,
            mature=self.maturity,
            birth_at=self.birth_at,
            transfer=self.transfer,
        )

    def body(self):
        return Habitat(speed=self.speed, basal=self.basal, growth=self.growth)


class Timescales(Genome):
    def __init__(self, mutation):
        gene = Trait(MEAN, low=LOW, high=HIGH, mutation=mutation)
        super().__init__(retention=gene, marker=gene)

    def founders(self, layout, rng):
        values = {}
        for key in self.traits:
            rank = rng.fork(key).uniform(*layout.shape).argsort(-1)
            values[key] = LOW + (rank.to(layout.dtype) + 0.5) * (
                (HIGH - LOW) / layout.slots
            )
        return values


class Development(Rotated):
    """Age limits vary independently at birth, including among the founders."""

    def __init__(self, field, form, jitter):
        super().__init__(field, form)
        self.jitter = jitter

    def develop(self, layout, placement, genes, rng):
        b = super().develop(layout, placement, genes, rng)
        draw = rng.fork("longevity").uniform(*layout.shape)
        delta = (draw * (2 * self.jitter + 1)).long() - self.jitter
        b["lifespan"] = self.cfg.budget.lifespan + delta
        b["allocation"] = layout.zeros()
        return b


class Allocations(Surroundings):
    """Additional interoception of the amount paid for a birth on the last step."""

    def forward(self, state, group, rng):
        return {
            **super().forward(state, group, rng),
            "allocation": state.groups[group].body["allocation"],
        }


class ChangingBody(OpenField):
    """Unannounced changes in actuator mounting independent of the organism's actions."""

    def __init__(self, cfg, founders, risk):
        super().__init__(cfg, founders)
        if not 0 <= risk <= 1:
            raise ValueError("Expected a per-tick probability")
        self.risk = risk

    def forward(self, state, intents, rng):
        result = super().forward(state, intents, rng)
        groups = {}
        for key, effect in result.groups.items():
            mount = effect.body["mount"]
            change = (
                rng.fork("accident").fork(key).uniform(*mount.shape) < self.risk
            ) & effect.survives
            allocation = torch.zeros_like(effect.body["energy"])
            births = effect.births
            if births is not None:
                # The engine applies a debit only to a successful bidder.
                committed = torch.full_like(allocation, self.cfg.budget.transfer)
                births = replace(
                    births, debited={**births.debited, "allocation": committed}
                )
            groups[key] = replace(
                effect,
                births=births,
                body={
                    **effect.body,
                    "mount": (mount + 4 * change.long()) % 8,
                    "allocation": allocation,
                },
                events={**effect.events, "change": change},
            )
        return replace(result, groups=groups)


class Individual(IntakeLearner):
    def __init__(self, *, express=True):
        super().__init__()
        self.express = express

    def forward(self, obs, memory, genes, rng):
        factor = genes["retention"]
        if not self.express:
            factor = torch.full_like(factor, MEAN)
        if "allocation" in obs:
            memory = {**memory, "previous": memory["previous"] - obs["allocation"]}
        return super().forward(obs, memory, {"retention": factor}, rng)


def build(cfg, risk, *, express=True, allocation=False, genome=None, debug=False):
    body = cfg.body()
    field = replace(body.field(), budget=cfg.budget())
    form = Physique(
        speed=body.speed, aperture=body.aperture, basal=cfg.basal, work=body.work
    )
    receptor = Allocations if allocation else Surroundings
    return Engine(
        ChangingBody(field, {GROUP: cfg.slots}, risk),
        {
            GROUP: Organism(
                cfg.slots,
                receptor(field, Senses(span=body.span, rays=8)),
                Individual(express=express),
                Development(field, form, cfg.jitter),
                Timescales(cfg.mutation) if genome is None else genome,
            )
        },
        debug=debug,
    )


@dataclass(frozen=True)
class Condition:
    interval: int
    basal: float = 0.020
    express: bool = True
    allocation: bool = False

    @property
    def risk(self):
        return 1 / self.interval if self.interval else 0.0

    @property
    def name(self):
        tags = [
            "fixed" if not self.interval else f"every-{self.interval}",
            "high" if self.basal == 0.025 else "low",
        ]
        if not self.express:
            tags.append("silent")
        if self.allocation:
            tags.append("allocation")
        return "-".join(tags)


def settings():
    for basal in (0.020, 0.025):
        for expressed in (True, False):
            for gap in (0, 128):
                yield Condition(gap, basal, expressed)
    for gap in (64, 256):
        yield Condition(gap)
    for gap in (0, 128):
        yield Condition(gap, allocation=True)


def bounds(cfg):
    return {
        "worlds": cfg.worlds,
        "slots": cfg.slots,
        "ticks": cfg.ticks,
        "low": [LOW] * len(LOCI),
        "high": [HIGH] * len(LOCI),
    }


def audit(data, condition, cfg):
    if data["condition"] != asdict(condition) or data["ecology"] != asdict(cfg):
        raise ValueError("Different life history or risk")
    q = torch.arange(cfg.slots, dtype=torch.float32) + 0.5
    total = (LOW + q * ((HIGH - LOW) / cfg.slots)).double().sum()
    return cohorts.verify(
        data, **bounds(cfg), interval=INTERVAL, initial=total.repeat(len(LOCI))
    )


def evolve(cfg, condition, device):
    sim = build(
        cfg, condition.risk, express=condition.express, allocation=condition.allocation
    )
    return {
        "condition": asdict(condition),
        "ecology": asdict(cfg),
        "torch": str(torch.__version__),
        "device": str(device),
        **cohorts.follow(
            sim.to(device),
            GROUP,
            LOCI,
            worlds=cfg.worlds,
            seed=cfg.seed,
            ticks=cfg.ticks,
            interval=INTERVAL,
        ),
    }


def study(base, out, device, *, resume=False):
    start = monotonic()
    for setting in settings():
        cfg = replace(base, basal=setting.basal)
        path = out / (setting.name + ".json.gz")
        cached = resume and path.exists()
        data = load(path) if cached else evolve(cfg, setting, device)
        census = audit(data, setting, cfg)
        if not cached:
            save(path, data)
        metrics = census.summary(LOCI)
        print(
            setting.name,
            *[
                round(metrics[k], 6)
                for k in ("survival", "retention", "marker", "births")
            ],
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/learning-ecology"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(Community(), args.out, args.device, resume=args.resume)
