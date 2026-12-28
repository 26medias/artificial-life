"""Feeding and injury can result from the very same contact."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Engine, Founders, Initial, Organism, Outcome, Resolution, select
from alife.habitats.current import Aperture, Current, Inflow, contact
from alife.habitats.sampling import SurfaceArray
from alife.physiology import Reserves


@dataclass(frozen=True)
class Meal:
    stores: Reserves = Reserves()
    food: int = 5
    damage: int = 5

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.food, self.damage)):
            raise ValueError("Nonnegative integer amounts required")

    def settle(self, reserves, active, effects, choice):
        feedback = select(active, contact(effects, choice))
        food = feedback.sum(-1) * self.food
        wound = feedback[..., 1] * self.damage
        stores, alive = self.stores.settle(reserves, active, food, wound)
        return stores, alive, feedback


class Feeder(Aperture):
    def develop(self, layout, placement, genes, rng):
        return {"feedback": layout.zeros(2), "reserves": placement["reserves"]}


class Sensors(SurfaceArray):
    def __init__(self, measures, *, internal=True):
        super().__init__()
        self.measures, self.internal = measures, internal

    def forward(self, state, group, rng):
        body = state.groups[group].body
        levels = self.measures.sense(body["reserves"])
        return {
            **super().forward(state, group, rng),
            "internal": levels if self.internal else torch.full_like(levels, 0.5),
        }


DEFAULT = Current(steps=48, persist=0.8, switch=0.1)


class Supply(Inflow):
    def __init__(self, cfg=DEFAULT, meal=Meal()):
        super().__init__(cfg)
        self.meal = meal

    def start(self, layouts, rng):
        setup = super().start(layouts, rng)
        layout = layouts[self.name]
        reserves = self.meal.stores.start(layout, rng.fork("reserves"))
        return Initial(
            setup.fields,
            {self.name: Founders(layout.founders(), {"reserves": reserves})},
        )

    def forward(self, state, intents, rng):
        if state.tick >= self.cfg.steps:
            raise ValueError("Current has ended")
        pop = state.groups[self.name]
        reserves, alive, feedback = self.meal.settle(
            pop.body["reserves"],
            pop.alive,
            state.fields["consequences"][:, state.tick],
            intents[self.name]["open"],
        )
        events = {"after": reserves, "touch": feedback}
        return Resolution(
            state.fields,
            {
                self.name: Outcome(
                    {"feedback": feedback, "reserves": reserves}, alive, events=events
                )
            },
        )


def build(brain, cfg=DEFAULT, meal=Meal(), *, slots=1, internal=True, debug=False):
    world = Supply(cfg, meal)
    body = Organism(slots, Sensors(meal.stores, internal=internal), brain, Feeder())
    return Engine(world, {world.name: body}, debug=debug)
