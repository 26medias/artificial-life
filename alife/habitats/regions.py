"""Voluntary contact with persistent material fields on grids and directed graphs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from alife.core import Habitat, Resolution, Sensor, gather
from alife.habitats.mosaic import ContactBody, Mosaic, Texture, digest
from alife.habitats.network import Hopper, Network, links
from alife.spatial import Box, Grid


@dataclass(frozen=True)
class Deposits:
    features: int = 6
    reliable: float = 0.85
    shuffled: bool = False
    track_chance: bool = False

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
            probability = gather(probability, order)
        return {
            **(
                {"chance": probability.reshape(w, *shape, 1)}
                if self.track_chance
                else {}
            ),
            "texture": marks.view(w, *shape, self.features),
            "yield": effects.view(w, *shape, 1),
        }


class Turnover(Habitat):
    """Replace local marks and effects after settlement, preserving resource mass.

    Wrap either a grid or a graph with a probability field. In every world
    an independent draw may exchange favorable and unfavorable regions.
    Each location's replacement draw is independent of local occupancy.
    """

    def __init__(self, habitat, *, rate, switch):
        super().__init__()
        if not 0 <= rate <= 1 or not 0 <= switch <= 1:
            raise ValueError("Expected probabilities in [0, 1]")
        self.habitat = habitat
        self.rate, self.switch = rate, switch

    def start(self, layouts, rng):
        scene = self.habitat.start(layouts, rng)
        fields = scene.fields
        if "chance" not in fields or fields["chance"].shape != fields["yield"].shape:
            raise ValueError("Track the probability of each new material")
        return scene

    def forward(self, state, intents, rng):
        result = self.habitat(state, intents, rng)
        fields = result.fields
        p = fields["chance"]
        marks = fields["texture"]

        def draw(key, shape):
            return rng.fork("turnover").fork(key).uniform(*shape, dtype=p.dtype)

        exchange = draw("exchange", (p.shape[0],) + (1,) * (p.ndim - 1)) < self.switch
        new_p = torch.where(exchange, 1 - p, p)
        fresh = draw("fresh", p.shape) < self.rate
        good = (draw("consequence", p.shape) < new_p).to(p.dtype)
        texture = 2 * draw("mark", marks.shape) - 1
        updated = {
            **fields,
            "chance": new_p,
            "texture": torch.where(fresh, texture, marks),
            "yield": torch.where(fresh, good, fields["yield"]),
        }
        return Resolution(updated, result.groups)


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


def anatomy(
    kind,
    founders,
    budget,
    *,
    field=Deposits(),
    noise=0.025,
    regrowth=0.12,
    maintenance=0.1,
    movement=0.04,
    dispersal=0.18,
):
    """Assemble interchangeable contact surfaces, receptors and intake motors."""
    if kind not in ("walker", "spatial", "rooted", "graph"):
        raise ValueError("Unknown contact body")
    kwargs = {
        "founders": founders,
        "budget": budget,
        "field": field,
        "regrowth": regrowth,
        "stock": 1.0,
    }
    costs = {"maintenance": maintenance, "uptake": 1.0, "work": movement}
    if kind == "graph":
        world = MarkedNetwork(links(100, (-4, -1, 1, 4)), **kwargs)
        sensor = NearbyMarks(noise=noise)
        body = Traverse(**costs)
    else:
        d = 3 if kind == "spatial" else 2
        length = 6 if d == 3 else 10
        grid = Grid(Box((float(length),) * d, True), (length,) * d)
        world = Regions(grid, dispersal=dispersal, **kwargs)
        sensor = Texture(grid, noise=noise)
        offsets = torch.cat([torch.eye(d), -torch.eye(d)])
        body = Reach(offsets, rooted=kind == "rooted", **costs)
    return world, sensor, body
