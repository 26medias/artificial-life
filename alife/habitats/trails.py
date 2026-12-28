"""Sample a moving scene with two different physical receptor arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from alife.core import RandomStream
from alife.habitats.optics import Scene, Window, camera, draw, leading
from alife.spatial import circle, entry_time, normalize
from alife.spatial.transport import Plume


@dataclass(frozen=True)
class Trails:
    window: Window = Window()
    compounds: int = 9
    sites: int = 8
    releases: int = 8
    diffusivity: float = 0.025
    loss: float = 0.28
    sensitivity: float = 8.0
    contrast: float = 2.5

    def __post_init__(self):
        w = self.window
        if (
            self.compounds <= w.channels
            or min(self.sites, self.releases) < 1
            or not 0 < self.sensitivity < math.inf
            or not 0 < self.contrast < math.inf
            or w.far + (w.frames - 1 + self.releases) * w.fast >= 4
            or 4 * math.sqrt(2 * self.plume.diffusivity * self.releases) > 4
        ):
            raise ValueError(
                "Incompatible sensor geometry, release history or response"
            )

    @property
    def plume(self):
        return Plume(self.window.box, self.diffusivity, self.loss)


def material_emission(texture, compounds: int, contrast: float):
    """Turn an unseen physical texture into a nonnegative unit mixture.

    Nonconstant cosine modes give each texture coordinate a different
    impact on the ratios. The observer never receives this matrix.
    """
    k = texture.shape[-1]
    if not 0 < k < compounds or not 0 < contrast < math.inf:
        raise ValueError("Need more compounds than texture coordinates")
    args = {"device": texture.device, "dtype": texture.dtype}
    band = torch.arange(1, k + 1, **args)
    molecule = torch.arange(compounds, **args) + 0.5
    basis = (math.pi / compounds * band[:, None] * molecule).cos() * math.sqrt(
        2 / compounds
    )
    return (contrast * (texture @ basis)).softmax(-1)


def environment(cfg: Trails, worlds, seed, index=0, *, device="cpu") -> Scene:
    """Draw all surfaces, removing paths that intersected the body in the past."""
    w = cfg.window
    scene = draw(w, worlds, seed, index, device=device)
    old = entry_time(
        w.box,
        scene.position,
        -(cfg.releases + w.frames - 1) * scene.velocity,
        w.radius + scene.radius,
    )
    return replace(scene, active=scene.active & old.isinf())


def scent(cfg: Trails, scene: Scene, *, flow=None):
    """Local log response to the mixed concentrations on the skin.

    The release preceding a frame is at the emitter's position one tick
    earlier. Remove an emitter by clearing its active flag for the whole
    history. Flow is optional and has shape [world, dimension].
    """
    w = cfg.window
    x = scene.position
    args = {"device": x.device, "dtype": x.dtype}
    n = len(x)
    age = torch.arange(1, cfg.releases + 1, **args)
    time = torch.arange(1 - w.frames, 1, **args)
    lag = (time[:, None] - age)[..., None, None]
    sources = x[:, None, None] + lag * scene.velocity[:, None, None]
    mixture = material_emission(scene.texture, cfg.compounds, cfg.contrast)
    amounts = mixture * scene.active[..., None]
    quantities = amounts[:, None, None].expand(n, w.frames, cfg.releases, -1, -1)
    receptors = w.radius * circle(cfg.sites, **args)
    if flow is not None:
        if flow.shape != (n, w.box.dim):
            raise ValueError("Expected one flow vector per world")
        flow = flow[:, None].expand(-1, w.frames, -1)
    readings = cfg.plume.sample(
        sources, quantities, receptors.expand(n, w.frames, -1, -1), flow=flow
    )
    return torch.log1p(cfg.sensitivity * readings)


def sense(cfg: Trails, scene: Scene, *, flow=None):
    """Only the measured bands and receptor responses cross this boundary."""
    return {"light": camera(cfg.window, scene), "odor": scent(cfg, scene, flow=flow)}


def visit(cfg: Trails, texture, seed, index, *, steps=1):
    """Return a scene with one incoming surface and independent surroundings.

    The first surface will touch during the requested tick at rest. None
    of the background paths will touch before or during it. Every active
    surface participates in the visual projection and emits into the mixture.
    """

    w = cfg.window
    if (
        texture.ndim != 2
        or texture.shape[1] != w.channels
        or not 1 <= steps <= w.horizon
    ):
        raise ValueError("Use one texture per world and a supported contact time")
    scene = environment(cfg, len(texture), seed, index, device=texture.device)
    rng = RandomStream(seed, texture.device, "visits", str(index))
    old = entry_time(
        w.box, scene.position, steps * scene.velocity, w.radius + scene.radius
    )
    scene = replace(scene, active=scene.active & old.isinf())
    radius = 0.115
    axis = normalize(scene.position[:, :1])
    speed = 0.075 + 0.05 * rng.fork("speed").uniform(len(texture), 1, 1)
    distance = w.radius + radius + (steps - 0.5) * speed
    path = leading(
        scene,
        axis * distance,
        -speed * axis,
        radius=torch.full_like(scene.radius[:, :1], radius),
    )
    adjusted = texture + w.noise * rng.fork("light").normal(*texture.shape)
    return replace(
        path,
        texture=torch.cat([texture[:, None], path.texture[:, 1:]], 1),
        color=torch.cat([adjusted[:, None], path.color[:, 1:]], 1),
    )
