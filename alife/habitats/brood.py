"""Add a paid, two-reserve life cycle to local feeding and physical depletion."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from alife.core import Births, Engine, Founders, Organism, select
from alife.habitats.roaming import DEFAULT_MEAL, Meadow, Reach, Tips, stores
from alife.spatial import Box, Grid, circle


@dataclass(frozen=True)
class Brood:
    founders: int = 12
    slots: int = 24
    initial: float = 8
    threshold: float = 10
    transfer: float = 5
    mature: int = 12
    youngest: int = 96
    oldest: int = 192
    dispersal: float = 1.5

    def __post_init__(self):
        if (
            any(
                type(x) is not int
                for x in (
                    self.founders,
                    self.slots,
                    self.mature,
                    self.youngest,
                    self.oldest,
                )
            )
            or not 1 <= self.founders <= self.slots
            or not 1 <= self.mature < self.youngest <= self.oldest
            or not 0 < self.transfer < self.threshold
            or self.initial <= 0
            or self.dispersal < 0
            or not all(
                math.isfinite(x)
                for x in (self.initial, self.threshold, self.transfer, self.dispersal)
            )
        ):
            raise ValueError("Invalid endowment, survival interval or birth request")


class Growth(Reach):
    def __init__(self, offsets, amount, life, *, anchored):
        super().__init__(offsets, amount, anchored=anchored)
        self.life = life

    def develop(self, layout, placement, genes, rng):
        u = rng.fork("age").uniform(*layout.shape, dtype=layout.dtype)
        span = self.life.oldest + 1 - self.life.youngest
        return {
            **super().develop(layout, placement, genes, rng),
            "lifespan": self.life.youngest + (u * span).long(),
            "paid": layout.zeros(dtype=torch.bool),
        }


class Nursery(Meadow):
    """A surviving parent can offer a transfer from each store.

    The runtime grants as many requests as there are free slots. Debit both
    stores and set the receipt only on acceptance. The receipt is a record
    for observers and does not enter the tip receptor.
    """

    def __init__(self, grid, life, meal=DEFAULT_MEAL, **kwargs):
        if max(life.initial, life.threshold) > min(
            meal.stores.capacity, meal.stores.strength
        ):
            raise ValueError("Incompatible reserve requirements")
        super().__init__(grid, {"bodies": life.founders}, meal, **kwargs)
        self.life = life
        self.dispersal = life.dispersal

    def place(self, layout, count, rng):
        start = super().place(layout, count, rng)
        return Founders(
            start.active,
            {
                **start.placement,
                "energy": layout.full(self.life.initial),
                "integrity": layout.full(self.life.initial),
            },
        )

    def forward(self, state, intents, rng):
        resolution = super().forward(state, intents, rng)
        old = state.groups["bodies"]
        raw = resolution.groups["bodies"]
        life = self.life
        age = old.age + 1
        expired = raw.survives & (age >= old.body["lifespan"])
        survives = raw.survives & ~expired
        full = stores(raw.body)
        request = survives & (age >= life.mature) & (full >= life.threshold).all(-1)
        placement = self.disperse(state.fields, raw.body, rng.fork("dispersal"))
        amount = torch.full_like(full[..., 0], life.transfer)
        paid = torch.zeros_like(request)
        births = Births(
            request,
            {**placement, "energy": amount, "integrity": amount},
            {
                "energy": full[..., 0] - amount,
                "integrity": full[..., 1] - amount,
                "paid": ~paid,
            },
        )
        outcome = replace(
            raw,
            survives=survives,
            births=births,
            body={**raw.body, "paid": paid},
            events={**raw.events, "eligible": request, "expired": expired},
        )
        return replace(resolution, groups={"bodies": outcome})


class Provisioning(Nursery):
    """Settle endowments that leave immediately, without a nursery slot.

    When disabled, record eligibility but keep every unit in the parent.
    Both treatments have the same aging, settlement and physical surface.
    """

    def __init__(self, *args, pay=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.pay = pay

    def forward(self, state, intents, rng):
        resolution = super().forward(state, intents, rng)
        outcome = resolution.groups["bodies"]
        body = dict(outcome.body)
        if self.pay:
            offer = outcome.births
            for key, value in offer.debited.items():
                body[key] = select(offer.request, value, body[key])
        return replace(
            resolution, groups={"bodies": replace(outcome, body=body, births=None)}
        )


class Outflow(Tips):
    """Additional internal receptor for the last physical resource export."""

    def __init__(self, grid, law, amount):
        super().__init__(grid, law)
        self.amount = amount

    def forward(self, state, group, rng):
        data = super().forward(state, group, rng)
        amount = (
            state.groups[group].body["paid"].to(data["internal"].dtype) * self.amount
        )
        data["outflow"] = self.law.sense(torch.stack((amount, amount), -1))
        return data


def build(
    brain,
    genome,
    life=Brood(),
    *,
    anchored=True,
    regrowth=0.25,
    meal=DEFAULT_MEAL,
    grid=None,
    offsets=None,
    stock_shift=(),
    sense_outflow=False,
    debug=False,
):
    if grid is None:
        grid = Grid(Box((8.0, 8.0), True), (8, 8))
    if offsets is None:
        offsets = 1.2 * circle(4)
    if offsets.shape[-1] != grid.box.dim:
        raise ValueError("Use one tip offset coordinate per axis")
    habitat = Nursery(grid, life, meal, regrowth=regrowth, stock_shift=stock_shift)
    sensor = (
        Outflow(grid, meal.stores, life.transfer)
        if sense_outflow
        else Tips(grid, meal.stores)
    )
    body = Growth(offsets, meal.food, life, anchored=anchored)
    return Engine(
        habitat,
        {"bodies": Organism(life.slots, sensor, brain, body, genome)},
        debug=debug,
    )
