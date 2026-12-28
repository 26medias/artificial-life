"""Voluntary contact with persistent material fields on grids and directed graphs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from alife.core import Sensor, gather
from alife.habitats.mosaic import ContactBody, Mosaic, digest
from alife.habitats.network import Hopper, Network


@dataclass(frozen=True)
class Deposits:
    features: int = 6
    reliable: float = 0.85
    shuffled: bool = False

    def __post_init__(self):
        if self.features < 1 or not 0.5 <= self.reliable <= 1:
            raise ValueError("Invalid mark dimensions or probability")

    def generate(self, layout, shape, rng):
        """Pair worlds by permuting complete marked resources across cells.

        One random, contiguous half of the first periodic axis is richer.
        The other half has the complementary probability. On a ring the first
        axis is just node order. Existing contacts never alter a mark's effect.
        """
        if not shape or min(shape) < 1 or shape[0] % 2:
            raise ValueError("Use an even first axis for the two regions")
        w, n = layout.worlds, math.prod(shape)

        def uniform(name, *shape):
            return rng.fork(name).uniform(w, *shape, dtype=layout.dtype)

        first = torch.arange(n, device=layout.device) // math.prod(shape[1:])
        split = (uniform("boundary", 1) * shape[0]).long()
        high = (first[None] - split).remainder(shape[0]) < shape[0] // 2
        probability = high.to(layout.dtype) * (2 * self.reliable - 1) + (
            1 - self.reliable
        )
        effects = (uniform("effect", n) < probability).to(layout.dtype)
        marks = 2 * uniform("mark", n, self.features) - 1
        if self.shuffled:
            order = uniform("assignment", n).argsort(-1)
            marks = gather(marks, order)
            effects = gather(effects, order)
        return {
            "texture": marks.view(w, *shape, self.features),
            "yield": effects.view(w, *shape, 1),
        }


class Regions(Mosaic):
    def __init__(self, *args, field=Deposits(), **kwargs):
        super().__init__(*args, features=field.features, **kwargs)
        self.field = field

    def initialize(self, layout, rng):
        marked = self.field.generate(layout, self.grid.shape, rng)
        capacity = torch.full_like(marked["yield"], self.stock)
        return {**marked, "stock": capacity.clone(), "ceiling": capacity}


class Reach(ContactBody):
    """Close in place on command zero. Otherwise reach or move to the chosen tip."""

    def __init__(self, offsets, **kwargs):
        super().__init__(offsets, **kwargs)
        if self.inertia:
            raise ValueError("A stationary refusal assumes immediate motor stopping")

    def forward(self, body, actions, genes, rng):
        choice = actions["intake"]
        opened = choice.ne(0)
        intent = super().forward(body, {"site": (choice - 1).clamp_min(0)}, genes, rng)
        return {
            "demand": intent["demand"] * opened,
            "cost": torch.where(opened, intent["cost"], self.maintenance),
            "velocity": intent["velocity"] * opened.unsqueeze(-1),
            "sample_delta": intent["sample_delta"] * opened.unsqueeze(-1),
        }


class MarkedNetwork(Network):
    def __init__(self, *args, field=Deposits(), **kwargs):
        super().__init__(*args, **kwargs)
        self.field = field

    def initialize(self, layout, rng):
        marked = self.field.generate(layout, (len(self.edges),), rng)
        capacity = torch.full_like(marked["yield"][..., 0], self.stock)
        return {
            **marked,
            "stock": capacity.clone(),
            "ceiling": capacity,
            "links": self.edges.expand(layout.worlds, -1, -1),
        }

    def assimilate(self, state, key, moved, amount, intent):
        value = gather(state.fields["yield"], moved["node"])[..., 0]
        return digest(value, amount, intent)


class NearbyMarks(Sensor):
    """All immediate endpoints are observed. No node numbers cross the boundary."""

    def __init__(self, *, noise=0.025):
        super().__init__()
        if noise < 0:
            raise ValueError("Nonnegative sensor noise required")
        self.noise = noise

    def forward(self, state, group, rng):
        body = state.groups[group].body
        endpoints = gather(state.fields["links"], body["node"])
        marks = gather(state.fields["texture"], endpoints.flatten(1)).view(
            *endpoints.shape, -1
        )
        if self.noise:
            marks = marks + self.noise * rng.fork("measurement").normal(
                *marks.shape, dtype=marks.dtype
            )
        return {"sites": marks, "feedback": body["feedback"]}


class Traverse(Hopper):
    """One positive command traverses an outgoing edge and samples its endpoint."""

    def develop(self, layout, placement, genes, rng):
        return {
            **super().develop(layout, placement, genes, rng),
            "feedback": layout.zeros(2),
        }

    def forward(self, body, actions, genes, rng):
        choice = actions["intake"]
        move = choice.ne(0)
        opened = move.to(body["energy"].dtype)
        return {
            "port": (choice - 1).clamp_min(0),
            "move": move,
            "demand": self.uptake * opened,
            "cost": self.maintenance + self.work * opened,
        }
