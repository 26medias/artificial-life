"""Short ray-cast histories and the corresponding first subsequent skin reading."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from alife.core import RandomStream, select
from alife.habitats.encounters import direction
from alife.spatial import Box, Surfaces, cast, circle, entry_time, normalize


@dataclass(frozen=True)
class Window:
    surfaces: int = 5
    channels: int = 6
    rays: int = 64
    frames: int = 4
    horizon: int = 5
    radius: float = 0.085
    small: float = 0.075
    large: float = 0.150
    slow: float = 0.035
    fast: float = 0.170
    near: float = 0.28
    far: float = 1.55
    reach: float = 2.2
    noise: float = 0.035

    def __post_init__(self):
        if (
            min(self.surfaces, self.channels, self.horizon) < 1
            or self.frames < 2
            or self.rays < 6
            or not 0 < self.small <= self.large
            or not 0 < self.slow <= self.fast
            or not 0 < self.near < self.far
            or not self.radius > 0
            or self.noise < 0
            or self.radius + self.large >= self.near
            or not 0 < self.reach < 4 - self.large
            or self.far + self.fast * max(self.horizon, self.frames - 1) >= 4
        ):
            raise ValueError(
                "Invalid panoramic history, surface sizes or physical bounds"
            )

    @property
    def box(self):
        return Box((8.0, 8.0), True)


@dataclass(frozen=True)
class Scene:
    """Observer-relative surfaces at the instant of the last frame."""

    position: torch.Tensor
    velocity: torch.Tensor
    radius: torch.Tensor
    color: torch.Tensor
    texture: torch.Tensor
    active: torch.Tensor


@dataclass(frozen=True)
class Sensations:
    images: torch.Tensor
    # Port 0 denotes no touch, followed by one circle of ports per future tick.
    port: torch.Tensor
    skin: torch.Tensor

    def to(self, device):
        return Sensations(
            self.images.to(device), self.port.to(device), self.skin.to(device)
        )


def draw(cfg, worlds, seed, index=0, *, device="cpu"):
    """Independent directions. Suppress trajectories that already hit the skin."""
    if worlds < 1:
        raise ValueError("At least one world is required")
    rng = RandomStream(seed, device, "optics", str(index))
    shape = worlds, cfg.surfaces

    def uniform(name, low, high):
        return low + (high - low) * rng.fork(name).uniform(*shape)

    pos = direction(uniform("bearing", 0.0, 2 * math.pi)) * uniform(
        "range", cfg.near, cfg.far
    ).unsqueeze(-1)
    velocity = direction(uniform("heading", 0.0, 2 * math.pi)) * uniform(
        "speed", cfg.slow, cfg.fast
    ).unsqueeze(-1)
    radius = uniform("size", cfg.small, cfg.large)
    touch = normalize(rng.fork("texture").normal(*shape, cfg.channels))
    visible = touch + cfg.noise * rng.fork("appearance").normal(*touch.shape)
    previous = entry_time(
        cfg.box, pos, -(cfg.frames - 1) * velocity, radius + cfg.radius
    )
    return Scene(pos, velocity, radius, visible, touch, previous.isinf())


def camera(cfg, scene):
    """Panorama at each instant. Only spectral measurements leave the camera."""
    p = scene.position
    worlds, n = p.shape[:2]
    t = torch.arange(1 - cfg.frames, 1, dtype=p.dtype, device=p.device)
    position = p[:, None] + t[None, :, None, None] * scene.velocity[:, None]

    def repeat(x):
        return x.unsqueeze(1).expand(-1, cfg.frames, *x.shape[1:]).flatten(0, 1)

    objects = Surfaces(
        position.reshape(-1, n, 2),
        repeat(scene.velocity),
        repeat(scene.radius),
        repeat(scene.color),
        repeat(scene.active),
    )
    count = worlds * cfg.frames
    origin = p.new_zeros(count, 1, 2)
    rays = circle(cfg.rays, device=p.device, dtype=p.dtype)
    basis = torch.eye(2, device=p.device, dtype=p.dtype).expand(count, 1, 2, 2)
    image = cast(
        cfg.box, objects, origin, origin, basis, rays, p.new_full((count, 1), cfg.reach)
    )
    return image.material.reshape(worlds, cfg.frames, cfg.rays, cfg.channels)


def skin(cfg, scene):
    """First future contact with the body, with finite temporal and angular resolution."""
    future = cfg.horizon * scene.velocity
    times = entry_time(cfg.box, scene.position, future, cfg.radius + scene.radius)
    time, index = times.masked_fill(~scene.active, torch.inf).min(1)
    touched = time.isfinite()
    duration = select(touched, time)
    rows = torch.arange(len(time), device=time.device)
    point = scene.position[rows, index] + future[rows, index] * duration[:, None]
    angle = torch.atan2(point[:, 1], point[:, 0])
    port = (angle * (cfg.rays / (2 * math.pi))).round().long().remainder(cfg.rays)
    tick = (duration * cfg.horizon).ceil().long().clamp(1, cfg.horizon)
    address = select(touched, 1 + (tick - 1) * cfg.rays + port)
    return address, select(touched, scene.texture[rows, index])


def sense(cfg, scene):
    return Sensations(camera(cfg, scene), *skin(cfg, scene))


def without_future_contact(cfg, scene):
    future = entry_time(
        cfg.box, scene.position, cfg.horizon * scene.velocity, cfg.radius + scene.radius
    )
    return replace(scene, active=scene.active & future.isinf())


def leading(scene, position, velocity, *, radius=None):
    """Set the first physical surface before casting. Every surface can occlude it."""

    def put(v, first):
        return torch.cat((first, v[:, 1:]), 1)

    return replace(
        scene,
        position=put(scene.position, position),
        velocity=put(scene.velocity, velocity),
        radius=scene.radius if radius is None else put(scene.radius, radius),
        active=put(scene.active, torch.ones_like(scene.active[:, :1])),
    )


def matching(cfg, worlds, seed, *, background=True):
    """Create trajectories with a shared present scene and different futures."""
    if cfg.frames != 4 or cfg.horizon != 5:
        raise ValueError(
            "The matched approach has a four-frame past and five-tick horizon"
        )
    scene = without_future_contact(cfg, draw(cfg, worlds, seed))
    if not background:
        scene = replace(scene, active=torch.zeros_like(scene.active))
    rng = RandomStream(seed, "cpu", "approach")
    axis = normalize(scene.position[:, :1])
    lateral = torch.stack((-axis[..., 1], axis[..., 0]), -1)
    turn = torch.where(rng.fork("side").uniform(worlds, 1, 1) < 0.5, -1.0, 1.0)
    speed = 0.055 + 0.095 * rng.fork("speed").uniform(worlds, 1, 1)
    delay = 3.25 + 1.6 * rng.fork("delay").uniform(worlds, 1, 1)
    clearance = cfg.radius + scene.radius[:, :1, None]
    distance = clearance + delay * speed
    s = (clearance + 0.045) / distance
    velocity = speed * axis
    near = speed * (-axis * (1 - s.square()).sqrt() + lateral * turn * s)
    return {
        k: leading(scene, distance * axis, v)
        for k, v in (("approach", -velocity), ("retreat", velocity), ("miss", near))
    }


def ambiguous(cfg, worlds, seed, index=0):
    """Double physical size, distance and velocity with a fixed observer radius."""
    scene = draw(cfg, worlds, seed, index)
    scene = replace(scene, active=torch.zeros_like(scene.active))
    axis = normalize(scene.position[:, :1])
    return {
        k: leading(
            scene,
            0.54 * scale * axis,
            -0.08 * scale * axis,
            radius=torch.full_like(scene.radius[:, :1], 0.075 * scale),
        )
        for k, scale in (("small", 1), ("large", 2))
    }
