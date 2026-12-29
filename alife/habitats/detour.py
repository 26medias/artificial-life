"""A finite energy budget, chemical receptors, physical whiskers and solid wood."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch

from alife.core import (
    Body,
    Engine,
    Founders,
    Habitat,
    Initial,
    Organism,
    Outcome,
    Resolution,
    Sensor,
)
from alife.neural.turning import Turning
from alife.spatial.barriers import field, intersects


@dataclass(frozen=True)
class Anatomy:
    pace: float = 0.12
    turn: float = 0.48
    radius: float = 0.115
    forward: float = 0.41
    spread: float = 0.27
    mouth: float = 0.265

    def __post_init__(self):
        if any(not isfinite(x) or x <= 0 for x in vars(self).values()):
            raise ValueError("Supply positive dimensions and movement limits")


DEFAULT = Anatomy()
MODES = (
    "intact",
    "no_touch",
    "no_smell",
    "no_bump",
    "no_whiskers",
    "swap_whiskers",
    "swap_smell",
)


def survey(x, y, phi, bump, blocks, sources, anatomy=DEFAULT, mode="intact"):
    """Concentration at the body and changes along two physical feelers."""
    vx, vy = torch.cos(phi), torch.sin(phi)
    dx, dy = anatomy.forward * vx, anatomy.forward * vy
    px, py = anatomy.spread * vy, anatomy.spread * vx
    here = field(x, y, sources)

    def end(a, b):
        strength = field(x + a, y + b, sources)
        # A receptor compares the tip concentration to that at the root.
        delta = 4 * (strength - here) / (strength + here + 1e-6)
        contact = intersects(x, y, a, b, blocks).to(x.dtype)
        return delta, contact

    left, one = end(dx + px, dy - py)
    right, two = end(dx - px, dy + py)
    if mode == "no_smell":
        left = right = here = torch.zeros_like(x)
    if mode in ("no_touch", "no_whiskers"):
        one = two = torch.zeros_like(x)
    if mode in ("no_touch", "no_bump"):
        bump = torch.zeros_like(x)
    if mode == "swap_whiskers":
        one, two = two, one
    if mode == "swap_smell":
        left, right = right, left
    return torch.stack((here, left, right, one, two, bump), -1)


def stride(phi, turn, anatomy=DEFAULT):
    new = phi + anatomy.turn * turn.clamp(-1, 1)
    return new, anatomy.pace * torch.cos(new), anatomy.pace * torch.sin(new)


def land(x, y, dx, dy, blocks, meals, anatomy=DEFAULT):
    """A blocked step turns in place. There is no automatic sliding."""
    blocked = intersects(x, y, dx, dy, blocks, anatomy.radius)
    a = torch.where(blocked, x, x + dx)
    b = torch.where(blocked, y, y + dy)
    fx, fy = meals.unbind(-1)
    fed = (
        (fx - a.unsqueeze(-1)).square() + (fy - b.unsqueeze(-1)).square()
        <= anatomy.mouth**2
    ).any(-1)
    return a, b, blocked.to(x.dtype), fed


class Antennae(Sensor):
    def __init__(self, anatomy=DEFAULT, mode="intact"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown receptor comparison")
        self.anatomy, self.mode = anatomy, mode

    def forward(self, state, group, rng):
        b = state.groups[group].body
        return {
            "readings": survey(
                b["x"],
                b["y"],
                b["phi"],
                b["bump"],
                state.fields["wood"][:, None],
                state.fields["air"][:, None],
                self.anatomy,
                self.mode,
            )
        }


class Legs(Body):
    def __init__(self, anatomy=DEFAULT):
        super().__init__()
        self.anatomy = anatomy

    def forward(self, body, actions, genes, rng):
        phi, dx, dy = stride(body["phi"], actions["turn"], self.anatomy)
        return {"phi": phi, "dx": dx, "dy": dy}


class Clearing(Habitat):
    """The trial ends at a meal or exhaustion. Inactive rows keep their answer."""

    def __init__(self, world, steps, anatomy=DEFAULT):
        super().__init__()
        if type(steps) is not int or steps < 1:
            raise ValueError("Provide an energy budget in whole steps")
        self.steps = steps
        self.anatomy = anatomy
        for name, width in (("start", 3), ("wood", 4), ("air", 3), ("meals", 2)):
            value = world[name]
            if (
                value.ndim != (2 if name == "start" else 3)
                or value.shape[0] != len(world["start"])
                or value.shape[-1] != width
                or not torch.isfinite(value).all()
            ):
                raise ValueError("Invalid " + name + " geometry")
            self.register_buffer("scene_" + name, value)
        if (self.scene_wood[..., 2:] <= 0).any() or (self.scene_air[..., 2] < 0).any():
            raise ValueError("Supply positive barrier sizes and nonnegative emission")

    def start(self, layouts, rng):
        layout = layouts["walker"]
        if layout.worlds != self.scene_start.shape[0] or layout.slots != 1:
            raise ValueError("Provide one new animal for each starting place")
        x, y, phi = self.scene_start[:, None].unbind(-1)
        start = Founders(
            layout.founders(),
            {
                "x": x,
                "y": y,
                "phi": phi,
                "bump": layout.zeros(),
                "energy": layout.full(self.steps),
                "fed": layout.zeros(dtype=torch.bool),
            },
        )
        return Initial(
            {"wood": self.scene_wood, "air": self.scene_air, "meals": self.scene_meals},
            {"walker": start},
        )

    def forward(self, state, intents, rng):
        b = state.groups["walker"].body
        moves = intents["walker"]
        x, y, bump, found = land(
            b["x"],
            b["y"],
            moves["dx"],
            moves["dy"],
            state.fields["wood"][:, None],
            state.fields["meals"][:, None],
            self.anatomy,
        )
        waiting = b["fed"]
        eat = found & ~waiting
        energy = b["energy"] - (~waiting).to(x.dtype)
        body = {
            k: torch.where(waiting, b[k], v)
            for k, v in {
                "x": x,
                "y": y,
                "phi": moves["phi"],
                "bump": bump,
                "energy": energy,
                "fed": found,
            }.items()
        }
        alive = body["fed"] | (energy > 0)
        return Resolution(
            state.fields,
            {
                "walker": Outcome(
                    body, alive, events={"ate": eat, "blocked": bump.bool() & ~waiting}
                )
            },
        )


def build(world, weights, steps, *, anatomy=DEFAULT, mode="intact", recurrent=True):
    """Assemble a single walker per field. The same network can drive every copy."""
    return Engine(
        Clearing(world, steps, anatomy),
        {
            "walker": Organism(
                1,
                Antennae(anatomy, mode),
                Turning(weights, recurrent=recurrent),
                Legs(anatomy),
            )
        },
    )
