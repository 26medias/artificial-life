"""Continuous frictionless contact between isolated pairs in periodic space."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from alife.spatial.geometry import Box, entry_time


@dataclass(frozen=True)
class Motion:
    position: Tensor
    velocity: Tensor
    distance: Tensor


@dataclass(frozen=True)
class Impact:
    first: Motion
    second: Motion
    time: Tensor
    impulse: Tensor


def collide(
    box: Box,
    x: Tensor,
    u: Tensor,
    y: Tensor,
    v: Tensor,
    radius: Tensor,
    *,
    inverse_first: float = 1.0,
    inverse_second: float = 1.0,
    restitution: float = 0.0,
) -> Impact:
    """Advance a collection of independent pairs by one tick.

    x and y are centers. u and v are incident velocities. radius is the
    sum of radii, with the spatial axis omitted. At entry, cancel or reflect
    the relative normal velocity. Both bodies then coast for the rest of the
    tick. An inverse mass of zero prescribes motion unaffected by contact.

    Use positive radii and ensure their sum plus maximum relative travel is
    below half the shortest period. The solver handles one impact per pair.
    A slight initial overlap is projected out without adding path length.
    """
    total = inverse_first + inverse_second
    if (
        not box.periodic
        or x.ndim < 1
        or x.shape[-1] != box.dim
        or not x.is_floating_point()
        or any(q.shape != x.shape for q in (u, y, v))
        or radius.shape != x.shape[:-1]
        or any(q.device != x.device or q.dtype != x.dtype for q in (u, y, v, radius))
        or min(inverse_first, inverse_second) < 0
        or not isfinite(total)
        or total <= 0
        or not 0 <= restitution <= 1
    ):
        raise ValueError(
            "Use compatible periodic pairs, nonnegative inverse masses and restitution in [0, 1]"
        )
    separation = box.displacement(y - x)
    relative = v - u
    time = entry_time(box, separation, relative, radius)
    t = time.clamp_max(1.0)
    delta = separation + relative * t[..., None]
    norm = delta.norm(dim=-1)
    # Coincident centers have no preferred normal. Fall back to the incoming
    # direction, and then to the first coordinate axis for a stationary pair.
    eps = torch.finfo(x.dtype).eps
    speed = relative.norm(dim=-1)
    fallback = torch.zeros_like(x)
    fallback[..., 0] = 1.0
    inward = torch.where(
        (speed > eps)[..., None], -relative / speed.clamp_min(eps)[..., None], fallback
    )
    normal = torch.where(
        (norm > eps)[..., None], delta / norm.clamp_min(eps)[..., None], inward
    )
    approach = -(relative * normal).sum(-1)
    magnitude = (1 + restitution) * approach.clamp_min(0) / total
    impulse = torch.where(time.isfinite(), magnitude, 0.0)
    penetration = (radius - separation.norm(dim=-1)).clamp_min(0) / total

    def advance(position, velocity, scale):
        final = velocity + (scale * impulse)[..., None] * normal
        offset = (scale * penetration)[..., None] * normal
        travel = velocity * t[..., None] + final * (1 - t)[..., None]
        length = velocity.norm(dim=-1) * t + final.norm(dim=-1) * (1 - t)
        return Motion(box.move(position, travel + offset)[0], final, length)

    return Impact(
        advance(x, u, -inverse_first), advance(y, v, inverse_second), time, impulse
    )
