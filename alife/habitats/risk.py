"""A body that needs food from moving surfaces which can also injure it."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Engine, Founders, Initial, Organism, Outcome, Resolution
from alife.habitats import encounters as e
from alife.habitats.retina import SpectralEye
from alife.physiology import Reserves


@dataclass(frozen=True)
class ContactLaw:
    stores: Reserves = Reserves(capacity=24, strength=28, maintenance=1, repair=1)
    food: int = 14
    damage: int = 18
    minimum_energy: int = 8

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (self.food, self.damage, self.minimum_energy)
            )
            or self.minimum_energy > self.stores.capacity
        ):
            raise ValueError("Use positive amounts and a feasible initial energy")

    def initial(self, layout, rng):
        u = rng.uniform(*layout.shape, 2, dtype=layout.dtype)
        span = self.stores.capacity - self.minimum_energy + 1
        return torch.stack(
            (
                (u[..., 0] * span).floor() + self.minimum_energy,
                (u[..., 1] * self.stores.strength).floor() + 1,
            ),
            -1,
        )


class Body(e.Motor):
    def develop(self, layout, placement, genes, rng):
        body = super().develop(layout, placement, genes, rng)
        return {**body, "reserves": placement["reserves"]}


class Eye(SpectralEye):
    def __init__(self, cfg, law):
        super().__init__(cfg)
        self.law = law

    def observe(self, fields, body):
        raw = super().observe(fields, body)
        # No separate speed, range, consequence, time or release cue.
        return {
            "spectrum": raw["spectrum"],
            "last_touch": raw["last_touch"],
            "feedback": raw["feedback"],
            "internal": self.law.stores.sense(body["reserves"]),
        }


def plan(cfg, law, layout, rng):
    return {
        **e.plan(cfg, layout, rng.fork("surfaces")),
        "plan.reserves": law.initial(layout, rng.fork("stores")),
    }


def placement(fields):
    return {"position": fields["plan.origin"], "reserves": fields["plan.reserves"]}


def advance(cfg, law, fields, body, active, intent, tick):
    # The geometric solver is shared with the original encounter experiments.
    # An empty world has no remaining subject with which to collide.
    fields = {**fields, "surfaces.active": fields["surfaces.active"] & active}
    fields, moved, event = e.advance(cfg, fields, body, intent, tick)
    counts = event["touch"]
    meals = counts.sum(-1)
    injuries = counts[..., 1]
    food = law.food * meals
    damage = law.damage * injuries
    reserves, survived = law.stores.settle(body["reserves"], active, food, damage)
    # Pulses are in units of one meal and one damaging contact respectively.
    moved["feedback"] = torch.stack((meals, injuries), -1)
    moved["reserves"] = reserves
    # No score is kept by this body. The training objective is computed outside.
    moved["balance"] = body["balance"]
    return fields, moved, survived, {"food": food, "damage": damage, "after": reserves}


class Habitat(e.Encounters):
    def __init__(self, cfg, law, *, schedule=plan):
        super().__init__(cfg)
        self.law = law
        self.schedule = schedule

    def start(self, layouts, rng):
        layout = layouts[self.group]
        data = self.schedule(self.cfg, self.law, layout, rng)
        return Initial(
            e.start(self.cfg, data),
            {self.group: Founders(layout.founders(), placement(data))},
        )

    def forward(self, state, intents, rng):
        pop = state.groups[self.group]
        fields, body, survived, events = advance(
            self.cfg,
            self.law,
            state.fields,
            pop.body,
            pop.alive,
            intents[self.group],
            state.tick,
        )
        return Resolution(fields, {self.group: Outcome(body, survived, events=events)})


def build(cfg, law, brain, *, schedule=plan, debug=False):
    """Select the initial field separately from the receptors, body and controller."""
    habitat = Habitat(cfg, law, schedule=schedule)
    subject = Organism(1, Eye(cfg, law), brain, Body(cfg))
    return Engine(habitat, {habitat.group: subject}, debug=debug)
