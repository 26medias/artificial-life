"""Host-side visitor motion and interchangeable light for branching experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

from alife.core import RandomStream
from alife.spatial import Box, Surfaces, cast, circle, entry_time, normalize

BOX = Box((5.2, 5.2), True)
RADIUS = 0.085
DISC = 0.115
RANGE = 2.2
SPEED = 0.13
THRUST = 0.065
FIRST = 0.25
DISTANCE = 0.9
ERROR = 0.035
STEPS = 8
PATHS = ("straight", "pursuit")


@dataclass(frozen=True)
class Meetings:
    """One draw per situation. Columns zero and one refer to physical trajectories."""

    palette: torch.Tensor
    errors: torch.Tensor
    first: torch.Tensor
    directions: torch.Tensor
    axis: torch.Tensor
    draws: torch.Tensor

    def to(self, device):
        return Meetings(*(getattr(self, k.name).to(device) for k in fields(self)))

    @property
    def count(self):
        return len(self.palette)


def draw(seed, count):
    """An orthonormal frame for two prior coatings and two novel alternatives."""
    if type(count) is not int or count < 1:
        raise ValueError("Draw at least one approach")
    rng = RandomStream(seed, "cpu", "visitors")
    matrix = rng.fork("frame").normal(count, 6, 4, dtype=torch.float64)
    q, r = torch.linalg.qr(matrix)
    q = q * r.diagonal(dim1=-2, dim2=-1).sign()[:, None, :]
    theta = rng.fork("geometry").uniform(count, 3, dtype=torch.float64) * (2 * math.pi)
    directions = torch.stack((theta.cos(), theta.sin()), -1)
    return Meetings(
        q.transpose(1, 2).contiguous().float(),
        ERROR * rng.fork("optical").normal(count, 2, 2, 6),
        (rng.fork("order").uniform(count) < 0.5).long(),
        directions[:, :2],
        directions[:, 2:],
        rng.fork("motion").uniform(STEPS, count, 1),
    )


def coatings(case, appearance):
    old = case.palette[:, :2]
    new = case.palette[:, 2:]
    if appearance == "same":
        return old, old
    if appearance == "shared":
        both = old[:, :1].expand_as(old)
        return both, both
    if appearance == "switched":
        return old, old.flip(1)
    if appearance == "novel":
        return old, new
    if appearance in ("close", "changed"):
        cosine = 0.95 if appearance == "close" else 0.80
        return old, cosine * old + math.sqrt(1 - cosine**2) * new
    raise ValueError("Unknown coating change")


@dataclass(frozen=True)
class Visitors:
    """Identifiers and labels stay at the host. Only surfaces are visible."""

    ids: torch.Tensor
    position: torch.Tensor
    material: torch.Tensor
    active: torch.Tensor
    velocity: torch.Tensor

    def observe(self, subject):
        # No absolute positions or optical flow are included in the result.
        objects = Surfaces(
            self.position.float(),
            self.velocity.float(),
            self.material.new_full(self.active.shape, DISC),
            self.material,
            self.active,
        )
        center = subject.float()
        return cast(
            BOX,
            objects,
            center,
            torch.zeros_like(center),
            torch.eye(2, device=center.device).expand(len(center), 1, 2, 2),
            circle(64, device=center.device),
            center.new_full((len(center), 1), RANGE),
        ).material

    def contact(self, subject, movement):
        """Use double precision and symmetric coordinates to preserve exact ties."""
        times = entry_time(
            BOX,
            self.position - subject,
            self.velocity - movement,
            subject.new_full(self.active.shape, DISC + RADIUS),
        ).masked_fill(~self.active, torch.inf)
        earliest = times.amin(-1, keepdim=True)
        return times.isfinite() & (times == earliest)

    def move(self):
        return self.position + self.velocity


def pair_axes(case):
    return torch.cat((case.axis, -case.axis), 1)


def guests(
    case,
    coating,
    *,
    encounter=None,
    position=None,
    subject=None,
    path="straight",
    rename=False,
):
    """The host can follow the subject but the subject cannot read that rule."""
    labels = torch.tensor([71, 204], device=case.palette.device).expand(case.count, 2)
    ids = labels.flip(1) if rename else labels
    if encounter is not None:
        if encounter not in (0, 1):
            raise ValueError("Two encounters precede the return")
        row = case.first if encounter == 0 else 1 - case.first
        active = row[:, None] == torch.arange(2, device=row.device)
        return Visitors(
            ids,
            FIRST * case.directions,
            coating + case.errors[:, 0],
            active,
            -SPEED * case.directions,
        )
    if path not in PATHS or position is None or subject is None:
        raise ValueError("Provide both positions and a visitor motion rule")
    direction = pair_axes(case) if path == "straight" else normalize(position - subject)
    return Visitors(
        ids,
        position,
        coating + case.errors[:, 1],
        torch.ones_like(ids, dtype=torch.bool),
        -SPEED * direction,
    )
