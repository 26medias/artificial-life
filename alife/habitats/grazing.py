"""Move over a changing surface. Work, intake and competition are local."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Initial, Outcome, Resolution, Sensor, select
from alife.habitats.pursuit import (
    AngularEye,
    Arena,
    HeadingBody,
    Pursuit,
    draws,
    propel,
)
from alife.spatial import Grid, circle
from alife.spatial.cover import Cover
from alife.spatial.sensors import Receptors


@dataclass(frozen=True)
class Ground:
    cells: int = 20
    span: float = 0.24
    reserve: float = 1.6
    capacity: float = 3.2
    cost: float = 0.045

    def __post_init__(self):
        if (
            self.cells < 1
            or self.span <= 0
            or not 0 < self.reserve <= self.capacity
            or self.cost < 0
        ):
            raise ValueError("Invalid geometry, energy budget or cost")

    def grid(self, arena):
        return Grid(arena.box, (self.cells,) * arena.box.dim)


class Grazer(HeadingBody):
    def __init__(self, cfg, ground):
        super().__init__(cfg)
        self.reserve = ground.reserve

    def develop(self, layout, placement, genes, rng):
        return {
            **super().develop(layout, placement, genes, rng),
            "energy": layout.full(self.reserve),
        }


class SurfaceArray(Sensor):
    """A full panorama and local scalar measurements at the same bearings."""

    def __init__(self, arena, ground, *, eye="intact", contact=True):
        super().__init__()
        self.eye = AngularEye(arena, eye)
        self.ring = Receptors(
            ground.grid(arena), "surface", circle(arena.rays) * ground.span
        )
        self.contact = contact

    def forward(self, state, group, rng):
        rays = self.eye(state, group, rng)
        if self.contact:
            near = self.ring(state, group, rng.fork("surface"))["samples"]
        else:
            p = rays["proximity"]
            near = torch.stack([torch.ones_like(p), torch.zeros_like(p)], -1)
        return {**rays, "samples": near}


class Grazing(Pursuit):
    """Contact and energy settlement after motion across a periodic surface."""

    def __init__(self, arena: Arena, ground: Ground, cover: Cover, *, replicas=None):
        if arena.threat:
            raise ValueError("The grazing assay has no pursuer")
        super().__init__(arena, replicas=replicas)
        self.ground = ground
        self.grid = ground.grid(arena)
        self.cover = cover

    def start(self, layouts, rng):
        group = super().start(layouts, rng).groups[self.name]
        layout = layouts[self.name]
        surface = self.cover.start(
            self.grid, layout.worlds, device=layout.device, dtype=layout.dtype
        )
        return Initial({"surface": surface}, {self.name: group})

    def forward(self, state, intents, rng):
        p = state.groups[self.name]
        layout = p.layout(p.body["position"].dtype)
        motor = draws(
            rng.fork("motor"), layout, self.replicas, layout.slots, normal=True
        )
        return self.advance(state, intents, motor)

    def advance(self, state, intents, motor):
        a = self.cfg
        p = state.groups[self.name]
        moved = propel(
            a.box,
            p,
            intents[self.name]["rotate"] + a.noise * motor,
            a.speed,
            corrections=a.projection_steps if a.collisions else 0,
        )
        surface, received = self.cover.contact(
            self.grid, state.fields["surface"], moved["position"], p.alive
        )
        available = moved["energy"] + received
        balance = (available - self.ground.cost).clamp(0, self.ground.capacity)
        live = p.alive & (balance > 0) if a.lethal else p.alive
        # Includes the actual expenditure and any discarded excess.
        loss = available - select(live, balance)
        moved["energy"] = balance
        return Resolution(
            {"surface": surface},
            {
                self.name: Outcome(
                    moved, live, events={"received": received, "loss": loss}
                )
            },
        )
