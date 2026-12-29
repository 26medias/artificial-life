"""Transfer an intake controller to local contact in a shared spatial field."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Engine, Founders, Organism, Outcome, Resolution, Sensor, select
from alife.habitats.mosaic import ContactBody, Mosaic, Texture
from alife.habitats.reserves import Meal
from alife.habitats.resource import Budget
from alife.spatial import Box, Grid, circle

DEFAULT_MEAL = Meal()


def stores(body):
    return torch.stack((body["energy"], body["integrity"]), -1)


class Reach(ContactBody):
    """Zero waits. A positive command opens the corresponding tip, starting at one."""

    def __init__(self, offsets, amount, *, anchored=False):
        super().__init__(
            offsets, rooted=anchored, uptake=amount, work=0.0, maintenance=0.0
        )

    def develop(self, layout, placement, genes, rng):
        return {
            **super().develop(layout, placement, genes, rng),
            "integrity": placement["integrity"],
        }

    def forward(self, body, actions, genes, rng):
        command = actions["intake"]
        site = (command - 1).clamp_min(0)
        intent = super().forward(body, {"site": site}, genes, rng)
        return {
            key: select(command != 0, intent[key])
            for key in ("velocity", "sample_delta", "demand")
        }


class Tips(Texture):
    """The internal receptor and all tip measurements, including depleted cells."""

    def __init__(self, grid, law, *, noise=0.025, internal=True, scramble=False):
        super().__init__(grid, noise=noise, scramble=scramble)
        self.law, self.internal = law, internal

    def forward(self, state, group, rng):
        obs = super().forward(state, group, rng)
        read = self.law.sense(stores(state.groups[group].body))
        return {
            **obs,
            "internal": read if self.internal else torch.full_like(read, 0.5),
        }


def mount_noise(rng, key, *shape, dtype=torch.float32):
    return 0.025 * rng.fork(key).normal(*shape, 4, 6, dtype=dtype)


class MountedTips(Sensor):
    """A tip retains the same measurement error when another tip is removed."""

    def __init__(self, receptors, mounts):
        super().__init__()
        self.receptors = receptors
        self.register_buffer("mounts", torch.tensor(mounts))

    def forward(self, state, group, rng):
        obs = self.receptors(state, group, rng)
        sites = obs["sites"]
        # Keep Nori's four original readings. Interleave a separate stream for
        # the four new arms. The brain receives only the attached receptors.
        first, extra = (
            mount_noise(rng, key, *sites.shape[:2], dtype=sites.dtype)
            for key in ("measurement", "between")
        )
        noise = torch.stack((first, extra), -2).flatten(-3, -2)
        return {**obs, "sites": sites + noise.index_select(-2, self.mounts)}


def mounted(brain, slots, *, reach=1.2, walk=False, regrowth=0.25):
    """Attach feeding tips at selected positions on an eight-point ring.

    A physical position keeps the same error stream when comparing two bodies.
    The order of the slots sets the controller's categorical action order.
    """
    if (
        not slots
        or any(type(v) is not int or not 0 <= v < 8 for v in slots)
        or len(slots) != len(set(slots))
    ):
        raise ValueError("Choose distinct slots from zero through seven")
    if not 0 < reach < 4:
        raise ValueError("Keep the reach below half the width of the field")
    sim = build(
        brain,
        offsets=(circle(8) * reach)[list(slots)],
        anchored=not walk,
        regrowth=regrowth,
        noise=0.0,
    )
    animal = sim.groups["bodies"]
    animal.sensor = MountedTips(animal.sensor, list(slots))
    return sim


@dataclass(frozen=True)
class RenewalCycle:
    """Alternate growth fractions after equal numbers of physical steps."""

    low: float
    high: float
    duration: int

    def __post_init__(self):
        if (
            not 0 <= self.low <= self.high <= 1
            or type(self.duration) is not int
            or self.duration < 1
        ):
            raise ValueError("Specify two growth fractions and a positive duration")

    def initial(self, layout, rng):
        return (rng.uniform(layout.worlds) * (2 * self.duration)).long()

    def rate(self, phase):
        return torch.where(phase < self.duration, self.low, self.high)


class Meadow(Mosaic):
    """Deplete food together, apply both reserve changes, then replenish the field."""

    def __init__(
        self,
        grid,
        founders,
        meal=DEFAULT_MEAL,
        *,
        types=6,
        features=6,
        regrowth=0.25,
        stock_shift=(),
    ):
        if meal.food <= 0:
            raise ValueError("A full cell must contain food")
        if stock_shift and (
            not grid.box.periodic
            or len(stock_shift) != grid.box.dim
            or any(type(i) is not int for i in stock_shift)
        ):
            raise ValueError("Use one integer shift per axis on a periodic grid")
        self.cycle = regrowth if isinstance(regrowth, RenewalCycle) else None
        super().__init__(
            grid,
            founders,
            Budget(reproduce=False),
            types=types,
            features=features,
            stock=float(meal.food),
            regrowth=regrowth
            if self.cycle is None
            else (regrowth.low + regrowth.high) / 2,
        )
        self.meal = meal
        self.stock_shift = tuple(stock_shift)

    def initialize(self, layout, rng):
        fields = super().initialize(layout, rng)
        if self.cycle is not None:
            fields["phase"] = self.cycle.initial(layout, rng.fork("phase"))
        return fields

    def renewal_rate(self, fields):
        if self.cycle is None:
            return self.regrowth
        return self.cycle.rate(fields["phase"])

    def replenish(self, fields):
        """Regrow on site before transporting stock. Material stays on the ground."""
        stock = super().replenish(fields)
        if self.stock_shift:
            axes = tuple(range(1, 1 + self.grid.box.dim))
            stock = torch.roll(stock, self.stock_shift, axes)
        return stock

    def place(self, layout, count, rng):
        start = super().place(layout, count, rng)
        x = self.meal.stores.start(layout, rng.fork("reserves"))
        return Founders(
            start.active,
            {
                "position": start.placement["position"],
                "energy": x[..., 0],
                "integrity": x[..., 1],
            },
        )

    def receive(self, state, key, moved, amount):
        pop = state.groups[key]
        safe = self.grid.sample(
            state.fields["yield"], moved["contact"], linear=False
        ).squeeze(-1)
        harm = 1 - safe
        damage = amount * harm * (self.meal.damage / self.meal.food)
        feedback = select(amount > 0, torch.stack((safe, harm), -1))
        after, alive = self.meal.stores.settle(
            stores(pop.body), pop.alive, amount, damage
        )
        body = {
            **pop.body,
            **moved,
            "energy": after[..., 0],
            "integrity": after[..., 1],
            "intake": amount,
            "feedback": feedback,
        }
        events = {
            "received": amount,
            "damage": damage,
            "touch": feedback,
            "after": after,
            "contact": moved["contact"],
        }
        return Outcome(body, alive, events=events)

    def forward(self, state, intents, rng):
        keys = sorted(state.groups)
        moved = {
            k: self.travel(state.fields, state.groups[k].body, intents[k]) for k in keys
        }
        demands = {k: intents[k]["demand"] for k in keys}
        stock, receipts = self.distribute(state.fields["stock"], moved, demands, keys)
        results = {k: self.receive(state, k, moved[k], receipts[k]) for k in keys}
        fields = {**state.fields, "stock": stock}
        fields["stock"] = self.replenish(fields)
        if self.cycle is not None:
            fields["phase"] = (fields["phase"] + 1) % (2 * self.cycle.duration)
        return Resolution(fields, results)


def build(
    brain,
    *,
    genome=None,
    grid=None,
    offsets=None,
    meal=DEFAULT_MEAL,
    slots=1,
    anchored=False,
    regrowth=0.25,
    stock_shift=(),
    internal=True,
    scramble=False,
    noise=0.025,
    debug=False,
):
    """Four tips and a continuous periodic plane unless other geometry is supplied."""
    if grid is None:
        grid = Grid(Box((8.0, 8.0), True), (8, 8))
    if offsets is None:
        offsets = 1.2 * circle(4)
    if offsets.shape[-1] != grid.box.dim:
        raise ValueError("Use one offset component per spatial axis")
    field = Meadow(
        grid, {"bodies": slots}, meal, regrowth=regrowth, stock_shift=stock_shift
    )
    receptor = Tips(
        grid, meal.stores, noise=noise, internal=internal, scramble=scramble
    )
    reach = Reach(offsets, meal.food, anchored=anchored)
    return Engine(
        field, {"bodies": Organism(slots, receptor, brain, reach, genome)}, debug=debug
    )
