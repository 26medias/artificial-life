"""A movable receptor with a fixed range and an independent position reading."""

from dataclasses import dataclass

import torch

from alife.spatial import Surfaces, cast, circle


@dataclass(frozen=True)
class Aperture:
    radius: float = 0.08
    choices: int = 8

    def __post_init__(self):
        if not self.radius > 0 or type(self.choices) is not int or self.choices < 2:
            raise ValueError(
                "Use a positive displacement and at least two alternatives"
            )

    def positions(self, reference):
        side = (
            circle(self.choices, device=reference.device, dtype=reference.dtype)
            * self.radius
        )
        return torch.cat((torch.zeros_like(side[:1]), side))


def read(cfg, scene, positions):
    """Measurement at the same instant for one or more apertures per body.

    Positions are [world, aperture, 2] in body coordinates. Return only the
    measured bands. Body position and future contact geometry do not change.
    """
    if (
        positions.ndim != 3
        or positions.shape[0] != len(scene.position)
        or positions.shape[-1] != 2
        or not positions.shape[1]
    ):
        raise ValueError("Provide receptor positions in the local plane")
    n, k, _ = positions.shape
    opts = {"device": positions.device, "dtype": positions.dtype}
    return cast(
        cfg.box,
        Surfaces(
            scene.position, scene.velocity, scene.radius, scene.color, scene.active
        ),
        positions,
        torch.zeros_like(positions),
        torch.eye(2, **opts).expand(n, k, 2, 2),
        circle(cfg.rays, **opts),
        positions.new_full((n, k), cfg.reach),
    ).material


def joints(position, rays):
    """Register the same displacement in each local ray's radial and tangential axes."""
    if position.shape[-1] != 2:
        raise ValueError("A planar aperture has two coordinates")
    units = circle(rays, device=position.device, dtype=position.dtype)
    left = torch.stack((-units[:, 1], units[:, 0]), -1)
    return torch.stack((position @ units.T, position @ left.T), -1)


def stack(history, image, position):
    """Append one reading with proprioception. Keep energy and action costs separate."""
    frames, rays, channels = history.shape[-3:]
    if image.shape != history.shape[:-3] + (
        rays,
        channels,
    ) or position.shape != history.shape[:-3] + (2,):
        raise ValueError("Match the new receptor to the existing eye and its position")
    x = torch.cat((history, image.unsqueeze(-3)), -3)
    side = joints(position, rays)
    posture = torch.cat(
        (history.new_zeros(*history.shape[:-3], frames, rays, 2), side.unsqueeze(-3)),
        -3,
    )
    return torch.cat((x, x.norm(dim=-1, keepdim=True), posture), -1)


def paired_range(cfg, worlds, seed, index=0, *, clutter=False):
    """Two surface scales project to the same view at the center.

    Both follow straight lines. At the horizon the smaller one's clearance
    from the center lies between half the body's radius and a full radius.
    """
    from dataclasses import replace

    from alife.core import RandomStream
    from alife.habitats.optics import draw, leading, without_future_contact
    from alife.spatial import normalize

    if cfg.horizon != 5 or cfg.radius != 0.085 or cfg.reach < 2.0:
        raise ValueError("The scale comparison assumes the original skin and horizon")
    rng = RandomStream(seed, "cpu", "offset", str(index))
    source = draw(cfg, worlds, seed, index)
    if clutter:
        source = without_future_contact(cfg, source)
    else:
        source = replace(source, active=torch.zeros_like(source.active))
    axis = normalize(source.position[:, :1])
    size = 0.052 + 0.028 * rng.fork("radius").uniform(worlds, 1)
    distance = 0.35 + 0.26 * rng.fork("distance").uniform(worlds, 1, 1)
    remaining = cfg.radius * (0.55 + 0.40 * rng.fork("clearance").uniform(worlds, 1, 1))
    speed = (distance - size[..., None] - remaining) / cfg.horizon
    return tuple(
        leading(source, distance * axis * k, -speed * axis * k, radius=size * k)
        for k in (1, 2)
    )
