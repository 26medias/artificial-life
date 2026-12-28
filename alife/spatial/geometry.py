"""Geometry for continuous worlds. No organism classes or behavioral labels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _constant(values: tuple, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Cache immutable geometry constants without a host transfer each tick.

    Never store a caller's tensor in this cache. Internal constants are kept
    out of inference mode so a later differentiable run can use them too.
    """
    return torch.tensor(values, device=device, dtype=dtype)


@dataclass(frozen=True)
class Box:
    """Uniformly bounded or periodic volume with origin at the zero vector."""

    lengths: tuple[float, ...]
    periodic: bool = False

    def __post_init__(self):
        object.__setattr__(self, "lengths", tuple(self.lengths))
        if not self.lengths or any(
            not math.isfinite(n) or n <= 0 for n in self.lengths
        ):
            raise ValueError("Each side length must be finite and positive")

    @property
    def dim(self) -> int:
        return len(self.lengths)

    def size(self, reference: Tensor) -> Tensor:
        return self._extent(reference).clone()

    def _extent(self, reference: Tensor) -> Tensor:
        return _constant(self.lengths, reference.device, reference.dtype)

    def displacement(self, diff: Tensor) -> Tensor:
        if self.periodic:
            size = self._extent(diff)
            return diff - size * (diff / size).round()
        return diff

    def move(self, position: Tensor, velocity: Tensor, dt=1.0) -> tuple[Tensor, Tensor]:
        """Periodic wrapping or elastic reflection, including multiple crossings."""
        target = position + dt * velocity
        size = self._extent(target)
        if self.periodic:
            return torch.remainder(target, size), velocity
        phase = torch.remainder(target, 2 * size)
        forward = (phase < size) & (phase > 0)
        step = torch.where(forward, velocity, -velocity)
        step = torch.where(phase == 0, velocity.abs(), step)
        step = torch.where(phase == size, -velocity.abs(), step)
        return torch.minimum(phase, 2 * size - phase), step


def circle(count: int, *, arc: float = 2 * math.pi, device=None, dtype=None) -> Tensor:
    """Equally spaced local ray directions. A narrow field centers on +x."""
    if count < 1 or not 0 < arc <= 2 * math.pi:
        raise ValueError("Positive ray count and arc in (0, 2π] required")
    angle = torch.arange(count, device=device, dtype=dtype or torch.float32)
    if arc < 2 * math.pi:
        angle = angle - (count - 1) * 0.5
    angle = angle * (arc / count)
    return torch.stack((angle.cos(), angle.sin()), -1)


def sphere(count: int, *, device=None, dtype=None) -> Tensor:
    """Fibonacci directions on a unit sphere."""
    if count < 1:
        raise ValueError("At least one direction is required")
    index = torch.arange(count, device=device, dtype=dtype or torch.float32)
    z = 1 - 2 * (index + 0.5) / count
    r = (1 - z.square()).clamp_min(0).sqrt()
    a = index * (math.pi * (3 - math.sqrt(5)))
    return torch.stack((r * a.cos(), r * a.sin(), z), -1)


def frame2d(heading: Tensor) -> Tensor:
    """Rows map forward and lateral directions from body to world coordinates."""
    x, y = heading.cos(), heading.sin()
    return torch.stack((x, y, -y, x), -1).unflatten(-1, (2, 2))


def normalize(x: Tensor, eps=1e-8) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


@dataclass(frozen=True)
class Surfaces:
    """A collection of spheres or discs with arbitrary observable channels.

    Positions and velocities [world, object, dimension], radius and active
    [world, object], material [world, object, feature]. Object order is
    internal to intersection testing. No indices enter the returned signals.
    """

    position: Tensor
    velocity: Tensor
    radius: Tensor
    material: Tensor
    active: Tensor

    @staticmethod
    def join(*items: Surfaces) -> Surfaces:
        if len(items) == 1:
            return items[0]
        return Surfaces(
            *(
                torch.cat([getattr(s, k) for s in items], 1)
                for k in Surfaces.__dataclass_fields__
            )
        )


@dataclass(frozen=True)
class Image:
    distance: Tensor
    present: Tensor
    material: Tensor
    motion: Tensor


def _read(values: Tensor, index: Tensor) -> Tensor:
    """Gather a visible object's properties at each pixel without a tiled tensor."""
    b, n, r = index.shape
    width = values.shape[-1]
    return torch.gather(
        values, 1, index.reshape(b, n * r, 1).expand(-1, -1, width)
    ).view(b, n, r, width)


def cast(
    box: Box,
    objects: Surfaces,
    origin: Tensor,
    velocity: Tensor,
    basis: Tensor,
    directions: Tensor,
    reach: Tensor,
    *,
    exclude: Tensor | None = None,
    available: Tensor | None = None,
    boundary: Tensor | None = None,
    chunk: int | None = None,
) -> Image:
    """Occluded egocentric image with a local velocity vector per ray.

    Observer arrays start with [world, observer]. Directions are normalized
    local vectors [ray, dimension]. A basis has one row per local axis.
    Exclude, if supplied, holds the observer's own surface index (or -1).
    An optional [world, observer, surface] boolean mask suppresses unavailable
    surfaces before finding the nearest intersection. It cannot enable an
    inactive surface or bring back the observer's own excluded surface.
    Periodic geometry uses the closest image of each surface. Choose reach
    plus the largest radius below half the shortest side in periodic worlds.
    The sensing horizon is exclusive. Ties resolve to the earlier surface, or the wall for a wall tie.
    """
    n = origin.shape[1]
    if available is not None and (
        available.shape != (*origin.shape[:2], objects.position.shape[1])
        or available.dtype != torch.bool
        or available.device != origin.device
    ):
        raise ValueError("Expected a boolean availability per observer and surface")
    if chunk is not None:
        if chunk <= 0:
            raise ValueError("Observer chunk must be positive")
        if n > chunk:
            images = []
            for start in range(0, n, chunk):
                segment = slice(start, start + chunk)
                images.append(
                    cast(
                        box,
                        objects,
                        origin[:, segment],
                        velocity[:, segment],
                        basis[:, segment],
                        directions,
                        reach[:, segment],
                        exclude=None if exclude is None else exclude[:, segment],
                        available=None if available is None else available[:, segment],
                        boundary=boundary,
                    )
                )
            return Image(
                *(
                    torch.cat([getattr(item, k) for item in images], 1)
                    for k in Image.__dataclass_fields__
                )
            )
    rays = directions @ basis
    # [world, observer, ray]
    limit = reach[..., None].expand(rays.shape[:-1])
    if box.periodic:
        wall = torch.full_like(limit, torch.inf)
    else:
        offset = torch.where(
            rays > 0, box._extent(origin) - origin.unsqueeze(-2), -origin.unsqueeze(-2)
        )
        nonparallel = rays.abs() > 1e-7
        t = offset / torch.where(nonparallel, rays, 1.0)
        wall = t.masked_fill(~nonparallel, torch.inf).amin(-1).clamp_min(0.0)

    count = objects.position.shape[1]
    if count:
        delta = box.displacement(
            objects.position[:, None, :, :] - origin[:, :, None, :]
        )
        # B x N x R x M intersections. Move tensors to the host only for logging.
        along = rays @ delta.transpose(-1, -2)
        squared = delta.square().sum(-1) - objects.radius[:, None, :].square()
        discriminant = along.square() - squared[:, :, None, :]
        enabled = objects.active[:, None, :]
        if available is not None:
            enabled = enabled & available
        if exclude is not None:
            enabled = enabled & (
                torch.arange(count, device=origin.device) != exclude[..., None]
            )
        valid = (along >= 0) & (discriminant >= 0) & enabled[:, :, None, :]
        entry = (along - discriminant.clamp_min(0).sqrt()).clamp_min(0)
        distance, index = entry.masked_fill(~valid, torch.inf).min(-1)
        visible = (distance < wall) & (distance < limit)
        material = _read(objects.material, index)
        target_velocity = _read(objects.velocity, index) * visible[..., None]
    else:
        distance = torch.full_like(limit, torch.inf)
        visible = torch.zeros_like(limit, dtype=torch.bool)
        material = origin.new_zeros(*limit.shape, objects.material.shape[-1])
        target_velocity = torch.zeros_like(rays)
    hit_wall = (wall < limit) & ~visible
    present = visible | hit_wall
    background = 0.0 if boundary is None else boundary * hit_wall[..., None]
    colors = torch.where(visible[..., None], material, background)
    relative = (target_velocity - velocity.unsqueeze(-2)) @ basis.transpose(-1, -2)
    motion = relative * present[..., None]
    return Image(
        torch.minimum(limit, torch.minimum(distance, wall)), present, colors, motion
    )


def entry_time(
    box: Box, separation: Tensor, velocity: Tensor, radius: Tensor
) -> Tensor:
    """First sphere contact in a tick, or infinity if the paths miss.

    Pass relative position and relative velocity, and the sum of both radii.
    For periodic geometry the nearest image is sufficient when the maximum
    relative displacement plus radius is below half the shortest side.
    """
    offset = box.displacement(separation)
    distance = offset.square().sum(-1) - radius.square()
    speed2 = velocity.square().sum(-1)
    approach = -(offset * velocity).sum(-1)
    discriminant = approach.square() - speed2 * distance
    # Rationalized smaller root avoids cancellation near initial contact.
    denominator = approach + discriminant.clamp_min(0).sqrt()
    t = distance / denominator.clamp_min(torch.finfo(distance.dtype).tiny)
    hit = (approach > 0) & (discriminant >= 0) & (t <= 1)
    return torch.where(distance <= 0, 0.0, t.masked_fill(~hit, torch.inf))
