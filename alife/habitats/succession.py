"""Reproduction from a body’s own energy on a changing surface."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from alife.core import Births, Habitat, Initial, Outcome, Resolution, select
from alife.habitats.grazing import Grazer, Grazing, SurfaceArray
from alife.habitats.pursuit import dim_surface_filter, direction


@dataclass(frozen=True)
class Life:
    founders: int = 14
    capacity: int = 24
    mature: int = 32
    age_min: int = 480
    age_max: int = 960
    birth_at: float = 2.65
    transfer: float = 1.28

    def __post_init__(self):
        if (
            not 1 <= self.founders <= self.capacity
            or not 0 <= self.mature < self.age_min <= self.age_max
            or not 0 < self.transfer < self.birth_at
        ):
            raise ValueError("Invalid cohort, life span or offspring endowment")


class InheritedEye(SurfaceArray):
    """View the same world with an individual, inherited optical sensitivity."""

    def forward(self, state, group, rng):
        obs = super().forward(state, group, rng)
        enabled = state.groups[group].body["sighted"]
        return {k: v if k == "samples" else select(enabled, v) for k, v in obs.items()}


class ThresholdEye(SurfaceArray):
    """Inherit sensitivity to dim surfaces while keeping all ground readings."""

    def forward(self, state, group, rng):
        image = super().forward(state, group, rng)
        samples = image.pop("samples")
        enabled = state.groups[group].body["sighted"]
        return {**dim_surface_filter(image, enabled), "samples": samples}


class AgingGrazer(Grazer):
    def __init__(self, arena, ground, life):
        super().__init__(arena, ground)
        self.life = life

    def develop(self, layout, placement, genes, rng):
        b = super().develop(layout, placement, genes, rng)
        length = self.life.age_max - self.life.age_min + 1
        ages = (rng.fork("lifespan").uniform(*layout.shape) * length).long()
        return {
            **b,
            "energy": placement.get("energy", b["energy"]),
            "lifespan": self.life.age_min + ages,
            "sighted": genes["sighted"].bool(),
        }


class BreedingSurface(Habitat):
    """Add local births and aging after an energy-based habitat resolves.

    The wrapped habitat settles feeding and mortality for its primary
    population. Other populations, such as an independently controlled
    hunter, retain their own outcomes. All initial state and disturbances
    are drawn by the original habitat under the same names.
    """

    def __init__(self, habitat, life, *, limited=False):
        super().__init__()
        arena, ground = habitat.cfg, habitat.ground
        if (
            not arena.lethal
            or arena.count != life.capacity
            or life.birth_at > ground.capacity
        ):
            raise ValueError("Use a finite energy budget and matching habitat capacity")
        self.habitat = habitat
        self.cfg = arena
        self.ground = ground
        self.name = habitat.name
        self.grid = habitat.grid
        self.cover = habitat.cover
        self.life = life
        self.limited = limited
        self.returns = replace(self.grid, ordered_deposits=True)

    def start(self, layouts, rng):
        scene = self.habitat.start(layouts, rng)
        occupants = replace(
            scene.groups[self.name],
            active=layouts[self.name].founders(self.life.founders),
        )
        return Initial(scene.fields, {**scene.groups, self.name: occupants})

    def forward(self, state, intents, rng):
        result = self.habitat(state, intents, rng)
        pop = state.groups[self.name]
        q = result.groups[self.name]
        b = q.body
        balance = b["energy"]
        # Excess was already removed and could not be stored. Leave it at
        # the same cell without reopening the current allocation of shares.
        offered = q.events["received"]
        excess = (
            pop.body["energy"] + offered - self.ground.cost - self.ground.capacity
        ).clamp_min(0)
        excess = torch.minimum(offered, excess)
        fields = result.fields
        returned = torch.zeros_like(offered)
        if self.limited:
            returned = excess
            surface = fields["surface"]
            stock = self.returns.deposit(
                surface[..., :1], b["position"], returned[..., None], linear=False
            )
            fields = {**fields, "surface": torch.cat([stock, surface[..., 1:]], -1)}
        age = pop.age + 1
        expired = q.survives & (age >= b["lifespan"])
        survive = q.survives & ~expired
        ready = survive & (age >= self.life.mature) & (balance >= self.life.birth_at)
        angles = (
            rng.fork("placement").uniform(*balance.shape, 2, dtype=balance.dtype)
            * 2
            * math.pi
        )
        point, _ = self.cfg.box.move(
            b["position"], 2.1 * self.cfg.radius * direction(angles[..., 0])
        )
        newborns = Births(
            ready,
            {
                "position": point,
                "heading": angles[..., 1],
                "energy": torch.full_like(balance, self.life.transfer),
            },
            {"energy": balance - self.life.transfer},
        )
        events = {
            **q.events,
            "expired": expired,
            "eligible": ready,
            "received": offered - returned,
            "returned": returned,
            "discarded": excess - returned,
            "loss": q.events["loss"] - returned + select(expired, balance),
        }
        groups = {**result.groups, self.name: Outcome(b, survive, newborns, events)}
        return Resolution(fields, groups)


class Succession(BreedingSurface):
    """Local births on a finite surface without a hunter."""

    def __init__(self, arena, ground, cover, life, *, limited=False):
        super().__init__(Grazing(arena, ground, cover), life, limited=limited)
