"""One self-propelled body and a passive mass on a renewable surface."""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass

import torch

from alife.core import Founders, Habitat, Initial, Outcome, Resolution
from alife.habitats.grazing import Ground
from alife.habitats.pursuit import direction, draws
from alife.spatial import Box, collide
from alife.spatial.cover import Cover


@dataclass(frozen=True)
class Track:
    side: float = 3.2
    radius: float = 0.08
    speed: float = 0.055
    turn: float = 0.40
    noise: float = 0.04
    rays: int = 24
    reach: float = 1.30
    disk: float = 0.14
    mass: float = 2.0
    retention: float = 0.45
    roughness: float = 5.0
    near: float = 0.50
    far: float = 1.25

    def __post_init__(self):
        if (
            not all(map(math.isfinite, astuple(self)))
            or min(
                self.side,
                self.radius,
                self.speed,
                self.turn,
                self.reach,
                self.disk,
                self.mass,
            )
            <= 0
            or min(self.noise, self.roughness) < 0
            or not 0 <= self.retention < 1
            or self.rays < 3
            or not self.radius + self.disk < self.near <= self.far < self.side / 2
            or self.reach + max(self.disk, self.radius) >= self.side / 2
        ):
            raise ValueError("Invalid motion, sensing or initial separation")
        # The disk's speed can increase by at most one propulsive speed
        # on impact, since the new normal component is a weighted average.
        if self.radius + self.disk + self.speed / (1 - self.retention) >= self.side / 2:
            raise ValueError("Possible collision with another periodic image")

    @property
    def box(self):
        return Box((self.side, self.side), True)


def settle(cover, surface, cells, work):
    """Work at two endpoint cells. Only the first body extracts stock."""
    demand = surface.new_zeros(len(surface), math.prod(surface.shape[1:-1]))
    demand.scatter_(1, cells[:, :1], 1.0)
    pressure = torch.zeros_like(demand).scatter_add_(1, cells, work)
    shape = surface.shape[:-1]
    surface, unit = cover.settle(surface, pressure.view(shape), demand.view(shape))
    return surface, unit.flatten(1).gather(1, cells[:, :1])


class Abrasion(Habitat):
    """Body turns and propels itself. The loose disk coasts after impacts."""

    name = "subject"

    def __init__(
        self,
        cfg: Track,
        ground: Ground,
        cover: Cover,
        *,
        replicas=None,
        visible=True,
        fixed=False,
    ):
        super().__init__()
        if math.sqrt(2) * cfg.side / ground.cells >= cfg.radius + cfg.disk:
            raise ValueError("Centers must occupy separate cells after movement")
        self.cfg = cfg
        self.grid = ground.grid(cfg)
        self.cover = cover
        self.replicas = replicas
        self.visible = visible
        self.fixed = fixed

    def start(self, layouts, rng):
        layout = layouts[self.name]
        if layout.slots != 1:
            raise ValueError("One propulsive body per world")
        a = self.cfg

        def u(key, *dims):
            return draws(rng.fork(key), layout, self.replicas, 1, *dims)

        position = u("start", 2) * a.side
        heading = u("heading") * math.tau
        distance = a.near + (a.far - a.near) * u("distance")
        offset = direction(math.tau * u("bearing")) * distance[..., None]
        fields = {
            "surface": self.cover.start(
                self.grid, layout.worlds, device=layout.device, dtype=layout.dtype
            ),
            "surfaces.position": a.box.move(position, offset)[0],
            "surfaces.velocity": layout.zeros(2),
            "surfaces.radius": layout.full(a.disk),
            "surfaces.material": layout.full(0.60, 1),
            "surfaces.active": layout.full(self.visible, dtype=torch.bool),
        }
        body = Founders(layout.founders(), {"position": position, "heading": heading})
        return Initial(fields, {self.name: body})

    def forward(self, state, intents, rng):
        a = self.cfg
        pop = state.groups[self.name]
        b, f = pop.body, state.fields
        layout = pop.layout(b["position"].dtype)
        noise = draws(rng.fork("motor"), layout, self.replicas, 1, normal=True)
        heading = b["heading"] + intents[self.name]["rotate"] + a.noise * noise
        impact = collide(
            a.box,
            b["position"],
            a.speed * direction(heading),
            f["surfaces.position"],
            a.retention * f["surfaces.velocity"],
            b["radius"] + f["surfaces.radius"],
            inverse_second=0.0 if self.fixed else 1 / a.mass,
        )
        active, passive = impact.first, impact.second
        cells = self.grid.cell_index(torch.cat([active.position, passive.position], 1))
        work = torch.cat([active.distance, a.roughness * passive.distance], 1) / a.speed
        surface, received = settle(self.cover, f["surface"], cells, work)
        events = {
            "received": received,
            "impulse": impact.impulse,
            "distance": active.distance,
            "displaced": passive.distance,
            "cells": cells[:, None, :],
            "work": work[:, None, :],
        }
        body = {
            **b,
            "position": active.position,
            "velocity": active.velocity,
            "heading": heading,
        }
        fields = {
            **f,
            "surfaces.position": passive.position,
            "surfaces.velocity": passive.velocity,
            "surface": surface,
        }
        return Resolution(fields, {self.name: Outcome(body, pop.alive, events=events)})
