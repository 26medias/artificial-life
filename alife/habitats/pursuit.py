"""Heading-limited bodies, an optical environment and a pursuing hazard.

The hazard is an explicit world mechanism. It is not a learned adversary.
Position and heading are continuous. The environment supplies no common
resource target, preferred direction, or group-level steering command.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from alife.core import Body, Founders, Habitat, Initial, Outcome, Resolution, select
from alife.spatial import Box, circle
from alife.spatial.sensors import Panorama


@dataclass(frozen=True)
class Arena:
    count: int = 14
    side: float = 4.0
    radius: float = 0.082
    speed: float = 0.065
    turn: float = 0.44
    noise: float = 0.065
    rays: int = 24
    reach: float = 1.65
    hazard_speed: float = 0.105
    hazard_turn: float = 0.52
    hazard_radius: float = 0.119
    detection: float = 1.85
    cooldown: int = 6
    interference: float = 0.0
    field: float = 0.72
    half_angle: float = 1.15
    collisions: bool = True
    projection_steps: int = 1
    threat: bool = True
    lethal: bool = True

    def __post_init__(self):
        if self.projection_steps < 1:
            raise ValueError("At least one overlap correction pass is required")
        if self.count < 2 or self.rays < 3:
            raise ValueError("Use at least two bodies and three rays")
        if (
            min(
                self.side,
                self.radius,
                self.speed,
                self.turn,
                self.reach,
                self.hazard_radius,
                self.detection,
                self.field,
            )
            <= 0
        ):
            raise ValueError("Sizes, reach and motor capacities must be positive")
        if self.reach + max(self.radius, self.hazard_radius) >= self.side / 2:
            raise ValueError("Periodic visibility must use the nearest image")
        if (
            min(
                self.noise,
                self.hazard_speed,
                self.hazard_turn,
                self.cooldown,
                self.interference,
            )
            < 0
        ):
            raise ValueError("Invalid hazard or noise")
        if not 0 < self.half_angle <= math.pi:
            raise ValueError("The acquisition half-angle must lie in (0,π]")

    @property
    def box(self):
        return Box((self.side, self.side), True)


def direction(angle: Tensor):
    return torch.stack([angle.cos(), angle.sin()], -1)


def draws(rng, layout, replicas, *shape, normal=False):
    """Optional common noise across candidate controllers, never across time."""
    n = layout.worlds if replicas is None else replicas
    if n < 1 or layout.worlds % n:
        raise ValueError("Replicates must evenly divide the world count")
    fn = rng.normal if normal else rng.uniform
    sample = fn(n, *shape, dtype=layout.dtype)
    if n == layout.worlds:
        return sample
    return sample.repeat(layout.worlds // n, *([1] * len(shape)))


def project_discs(box, position, radius, alive):
    """One simultaneous overlap correction. Equal and opposite for each pair."""
    delta = box.displacement(position[:, :, None, :] - position[:, None, :, :])
    distance = delta.square().sum(-1).clamp_min(1e-12).sqrt()
    overlap = (radius[:, :, None] + radius[:, None, :] - distance).clamp_min(0)
    enable = alive[:, :, None] & alive[:, None, :]
    offset = delta * (enable * overlap / distance).unsqueeze(-1)
    return box.move(position, offset.sum(2) * 0.5)[0]


def propel(box, population, turn, speed, *, corrections=0):
    """Move a cohort, then resolve contact within it by simultaneous projection."""
    b = population.body
    heading = b["heading"] + turn
    velocity = speed * direction(heading)
    position, _ = box.move(b["position"], velocity)
    for _ in range(corrections):
        position = project_discs(box, position, b["radius"], population.alive)
    return {**b, "heading": heading, "velocity": velocity, "position": position}


class HeadingBody(Body):
    """A constant propulsive speed and a single bounded turn actuator."""

    def __init__(self, cfg: Arena, *, material=0.22):
        super().__init__()
        self.speed = cfg.speed
        self.turn = cfg.turn
        self.radius = cfg.radius
        self.material = material

    def develop(self, layout, placement, genes, rng):
        return {
            **placement,
            "velocity": self.speed * direction(placement["heading"]),
            "radius": layout.full(self.radius),
            "material": layout.full(self.material, 1),
        }

    def forward(self, body, actions, genes, rng):
        return {"rotate": self.turn * actions["turn"].clamp(-1.0, 1.0)}


def dim_surface_filter(image, sensitivity=None):
    """Blank dim surfaces after casting, optionally per individual.

    Sensitivity is a boolean [world, slot] tensor. Foreground surfaces still
    occlude more distant ones. In this arena peers have reflectance .22 and
    the pursuer has reflectance .86.
    """
    keep = image["material"].squeeze(-1) > 0.5
    if sensitivity is not None:
        if sensitivity.shape != keep.shape[:-1] or sensitivity.dtype != torch.bool:
            raise ValueError("Expected one sensitivity flag per body")
        keep = keep | sensitivity[..., None]
    return {k: select(keep, v) for k, v in image.items()}


class AngularEye(Panorama):
    """A full local panorama with optional optical interventions on peers.

    One population plus the external surface field. No index crosses the
    receptor boundary. Neither intervention alters physical bodies or the
    hazard's ability to attack them.
    """

    modes = (
        "intact",
        "transparent",
        "scrambled",
        "motionless",
        "monochrome",
        "occluded",
    )

    def __init__(self, cfg: Arena, mode="intact"):
        if mode not in self.modes:
            raise ValueError("Unknown sensory intervention")
        super().__init__(cfg.box, circle(cfg.rays), cfg.reach)
        self.mode = mode
        self.speed = cfg.speed

    def forward(self, state, group, rng):
        image = super().forward(state, group, rng)
        if self.mode == "occluded":
            # Analyst intervention after casting. An occupied ray can obscure
            # the hazard without reporting the foreground body to the subject.
            return dim_surface_filter(image)
        return image

    def surfaces(self, state, group, rng):
        surfaces, index = super().surfaces(state, group, rng)
        if self.mode == "intact":
            return surfaces, index
        pop = state.groups[group]
        n = pop.uid.shape[1]
        offset = 0
        for key, other in state.groups.items():
            if key == group:
                break
            offset += other.uid.shape[1]
        peers = slice(offset, offset + n)
        if self.mode == "transparent":
            active = surfaces.active.clone()
            active[:, peers] = False
            surfaces = replace(surfaces, active=active)
        if self.mode == "monochrome":
            surfaces = replace(
                surfaces, material=torch.full_like(surfaces.material, 0.22)
            )
        if self.mode in {"scrambled", "motionless"}:
            v = surfaces.velocity.clone()
            if self.mode == "scrambled":
                angle = rng.uniform(state.worlds, n, dtype=v.dtype) * 2 * math.pi
                v[:, peers] = self.speed * direction(angle)
            else:
                v[:, peers] = 0.0
            surfaces = replace(surfaces, velocity=v)
        return surfaces, index


def strike(cfg, relative, heading, alive, ready, draw):
    """Single nearest strike. Peripheral bodies may interfere with acquisition.

    Within contact distance the nearest body can be struck from any angle.
    Additional bodies in a forward cone can each interfere. Group heading and
    spacing never enter this routine as aggregate objectives.
    """
    squared = relative.square().sum(-1)
    distance_squared, target = squared.masked_fill(~alive, torch.inf).min(-1)
    attempt = ready & (distance_squared <= (cfg.radius + cfg.hazard_radius) ** 2)
    candidate = torch.arange(alive.shape[1], device=alive.device) == target[:, None]
    forward = (relative * direction(heading)[:, None, :]).sum(-1)
    in_field = (squared < cfg.field**2) & (
        forward >= math.cos(cfg.half_angle) * squared.sqrt()
    )
    rivals = (alive & ~candidate & in_field).sum(-1)
    probability = (1.0 + rivals.to(relative.dtype)).pow(-cfg.interference)
    caught = candidate & (attempt & (draw < probability))[:, None]
    return caught, attempt, probability


class Pursuit(Habitat):
    """A local pursuit mechanism in a uniform periodic arena."""

    name = "cohort"

    def __init__(self, cfg: Arena, *, replicas=None):
        super().__init__()
        self.cfg = cfg
        self.replicas = replicas

    def start(self, layouts, rng):
        cfg = self.cfg
        layout = layouts[self.name]
        n = layout.slots
        if n != cfg.count:
            raise ValueError("Cohort size must match the arena")

        def u(key, *dims):
            return draws(rng.fork(key), layout, self.replicas, *dims)

        position = u("points", n, 2) * cfg.side
        heading = u("heading", n) * 2 * math.pi
        facing = u("hazard-heading") * 2 * math.pi

        def hazard(value, *dims, dtype=None):
            return torch.full(
                (layout.worlds, *dims),
                value,
                device=layout.device,
                dtype=dtype or layout.dtype,
            )

        fields = {
            "surfaces.position": u("hazard-point", 1, 2) * cfg.side,
            "surfaces.velocity": cfg.hazard_speed * direction(facing[:, None]),
            "surfaces.radius": hazard(cfg.hazard_radius, 1),
            "surfaces.material": hazard(0.86, 1, 1),
            "surfaces.active": hazard(cfg.threat, 1, dtype=torch.bool),
            "facing": facing,
            "recovery": hazard(0, dtype=torch.long),
            "attempt": hazard(False, dtype=torch.bool),
            "chance": hazard(0.0),
        }
        return Initial(
            fields,
            {
                self.name: Founders(
                    layout.founders(), {"position": position, "heading": heading}
                )
            },
        )

    def forward(self, state, intents, rng):
        cfg = self.cfg
        box = cfg.box
        p = state.groups[self.name]
        b = p.body
        layout = p.layout(b["position"].dtype)
        fields = state.fields

        def noise(key, *shape):
            return draws(rng.fork(key), layout, self.replicas, *shape, normal=True)

        turn = intents[self.name]["rotate"] + cfg.noise * noise("motor", layout.slots)
        next_body = propel(
            box,
            p,
            turn,
            cfg.speed,
            corrections=cfg.projection_steps if cfg.collisions else 0,
        )
        position = next_body["position"]
        if not cfg.threat:
            return Resolution(fields, {self.name: Outcome(next_body, p.alive)})

        # The pursuit direction uses the previous snapshot. The hazard turns
        # toward the nearest detectable center with finite angular speed.
        source = fields["surfaces.position"]
        delta = box.displacement(b["position"] - source)
        d2, index = delta.square().sum(-1).masked_fill(~p.alive, torch.inf).min(-1)
        close = delta.gather(1, index[:, None, None].expand(-1, 1, 2)).squeeze(1)
        facing = fields["facing"]
        target = torch.atan2(close[:, 1], close[:, 0])
        diff = target - facing
        rotation = torch.atan2(diff.sin(), diff.cos()).clamp(
            -cfg.hazard_turn, cfg.hazard_turn
        )
        visible = d2 <= cfg.detection**2
        heading = facing + torch.where(visible, rotation, 0.0) + 0.04 * noise("pursuit")
        velocity = cfg.hazard_speed * direction(heading[:, None])
        point, _ = box.move(source, velocity)
        draw = draws(rng.fork("attempt"), layout, self.replicas)
        recovery = fields["recovery"]
        caught, attempt, chance = strike(
            cfg,
            box.displacement(position - point),
            heading,
            p.alive,
            recovery == 0,
            draw,
        )
        next_fields = {
            **fields,
            "surfaces.position": point,
            "surfaces.velocity": velocity,
            "facing": heading,
            "recovery": torch.where(attempt, cfg.cooldown, (recovery - 1).clamp_min(0)),
            "attempt": attempt,
            "chance": chance,
        }
        survives = p.alive & ~caught if cfg.lethal else p.alive
        result = Outcome(next_body, survives, events={"caught": caught})
        return Resolution(next_fields, {self.name: result})
