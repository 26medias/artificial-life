"""Continuous contact with moving materials of initially unknown consequence."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from alife.core import (
    Body,
    Engine,
    Founders,
    Habitat,
    Initial,
    Layout,
    Organism,
    Outcome,
    Resolution,
    Sensor,
)
from alife.spatial import Box, Surfaces, cast, circle, normalize


@dataclass(frozen=True)
class Passage:
    steps: int = 96
    period: int = 12
    surfaces: int = 4
    side: float = 4.0
    materials: int = 4
    channels: int = 6
    rays: int = 32
    reach: float = 1.35
    radius: float = 0.085
    disc: float = 0.115
    launch: float = 0.95
    offset: float = 0.10
    slow: float = 0.075
    fast: float = 0.135
    aim: bool = True
    optical_noise: float = 0.035
    thrust: float = 0.065
    inertia: float = 0.0
    cost: float = 0.004
    fatigue: float = 0.0
    reverse: bool = False
    unpredictable: bool = False
    prior: str = "balanced"
    motion_probability: float = 0.0
    measure_speed: bool = False
    speed_zero: float = 0.0
    speed_scale: float = 0.1

    def __post_init__(self):
        if min(self.steps, self.period, self.surfaces, self.channels, self.rays) < 1:
            raise ValueError("Invalid encounter dimensions")
        if not math.isfinite(self.speed_zero) or not (0 < self.speed_scale < math.inf):
            raise ValueError("Invalid speed calibration")
        if not 0 <= self.motion_probability <= 1:
            raise ValueError("Invalid motion contingency")
        if self.motion_probability and (self.slow == self.fast or self.unpredictable):
            raise ValueError(
                "Motion contingencies require varied speeds and persistent effects"
            )
        if self.prior not in {"balanced", "independent", "clustered"}:
            raise ValueError("Unknown assignment law")
        if self.materials < 2 or (self.prior == "balanced" and self.materials % 2):
            raise ValueError(
                "Need at least two materials and an even count for exact balance"
            )
        if self.unpredictable and self.prior != "balanced":
            raise ValueError(
                "Choose either a material law or independent outcomes per contact"
            )
        if (
            min(self.side, self.reach, self.radius, self.disc, self.launch, self.thrust)
            <= 0
        ):
            raise ValueError("Lengths and motor speed must be positive")
        if (
            min(self.offset, self.slow, self.optical_noise, self.cost) < 0
            or self.fast < self.slow
        ):
            raise ValueError("Invalid stimulus or movement range")
        if not 0 <= self.inertia < 1 or not 0 <= self.fatigue <= 1:
            raise ValueError("Invalid motor dynamics")
        if self.launch <= self.radius + self.disc:
            raise ValueError("New surfaces must start outside the body")
        if (
            max(
                self.reach + self.disc,
                self.fast + self.thrust + self.radius + self.disc,
                math.hypot(self.launch, self.offset),
            )
            >= self.side / 2
        ):
            raise ValueError("Motion or sensing exceeds the nearest periodic image")

    @property
    def feature_width(self):
        return self.channels + (2 if self.measure_speed else 0)

    @property
    def box(self):
        return Box((self.side, self.side), True)

    @property
    def releases(self):
        return (self.steps + self.period - 1) // self.period


def direction(angle: Tensor):
    return torch.stack((angle.cos(), angle.sin()), -1)


def assignments(cfg, uniform):
    """Preserve the random order across laws and vary how many signs are positive.

    The number of positive materials is independent of the permutation. For a
    binomial count a uniformly chosen subset has conditionally independent signs
    given the common probability of a positive outcome.
    """
    order = uniform("effects", cfg.materials).argsort(-1)
    if cfg.prior == "balanced":
        return order < cfg.materials // 2
    chance = 0.5
    if cfg.prior == "clustered":
        chance = torch.where(uniform("climate", 1) < 0.5, 0.2, 0.8)
    count = (uniform("count", cfg.materials) < chance).sum(-1, keepdim=True)
    return order < count


def palette(cfg: Passage, layout: Layout, rng):
    """The physical signatures shared by repeated surfaces in each world."""
    return normalize(
        rng.fork("spectra").normal(
            layout.worlds, cfg.materials, cfg.channels, dtype=layout.dtype
        )
    )


def plan(cfg: Passage, layout: Layout, rng, *, spectra=None):
    """Exogenous draws. Only the actual scene can be sampled by the receptors."""
    if layout.slots != 1:
        raise ValueError("This assay uses one test subject per world")
    w = layout.worlds
    n = cfg.surfaces - 1 + cfg.releases

    def uniform(name, *shape):
        return rng.fork(name).uniform(w, *shape, dtype=layout.dtype)

    if spectra is None:
        spectra = palette(cfg, layout, rng)
    elif (
        spectra.shape != (w, cfg.materials, cfg.channels)
        or spectra.device != layout.device
        or spectra.dtype != layout.dtype
        or not torch.allclose(spectra.norm(dim=-1), torch.ones_like(spectra[..., 0]))
    ):
        raise ValueError("Supply one unit signature per world and material")
    effects = assignments(cfg, uniform)
    selection = (uniform("surfaces", n) * cfg.materials).long()
    tactile = spectra.gather(1, selection[..., None].expand(w, n, cfg.channels))
    good = effects.gather(1, selection)
    if cfg.unpredictable:
        good = uniform("independent", n) < 0.5
    optical = tactile + cfg.optical_noise * rng.fork("noise").normal(
        *tactile.shape, dtype=layout.dtype
    )
    angle = 2 * math.pi * uniform("angle", n)
    bearing = direction(angle)
    lateral = torch.stack((-bearing[..., 1], bearing[..., 0]), -1)
    offset = cfg.offset * (uniform("offset", n, 1) * 2 - 1)
    start = cfg.launch * bearing + offset * lateral
    speed = cfg.slow + (cfg.fast - cfg.slow) * uniform("speed", n, 1)
    if cfg.motion_probability:
        # Only consequences change. No speed class or mapping enters the sensor.
        depends_on_speed = uniform("contingency", 1) < cfg.motion_probability
        positive_above = uniform("polarity", 1) < 0.5
        fast = speed[..., 0] > 0.5 * (cfg.slow + cfg.fast)
        good = torch.where(depends_on_speed, fast == positive_above, good)
    drift = direction(2 * math.pi * uniform("drift", n))
    tangent = -bearing if cfg.aim else drift
    older = cfg.surfaces - 1
    # Initial background discs follow independent headings. They can contact
    # the subject just like any later disc.
    if older:
        radius = 0.5 * cfg.side
        r = cfg.launch + (radius - cfg.launch) * uniform("distance", older, 1)
        start = torch.cat([r * bearing[:, :older], start[:, older:]], 1)
        tangent = torch.cat([drift[:, :older], tangent[:, older:]], 1)
    return {
        "plan.origin": cfg.side * uniform("origin", 1, 2),
        "plan.offset": start,
        "plan.velocity": speed * tangent,
        "plan.material": optical,
        "plan.touch": tactile,
        "plan.good": good,
    }


def start(cfg, data):
    pos = data["plan.origin"]
    n = cfg.surfaces
    return {
        **data,
        "surfaces.position": cfg.box.move(pos, data["plan.offset"][:, :n])[0],
        "surfaces.velocity": data["plan.velocity"][:, :n],
        "surfaces.radius": pos.new_full((pos.shape[0], n), cfg.disc),
        "surfaces.material": data["plan.material"][:, :n],
        "surfaces.active": pos.new_ones((pos.shape[0], n), dtype=torch.bool),
        "contact_spectrum": data["plan.touch"][:, :n],
        "positive": data["plan.good"][:, :n],
    }


def release(cfg, fields, position, number):
    """Replace the oldest surface with one released relative to the body now."""
    i = cfg.surfaces - 1 + number

    def next_draw(key):
        return fields["plan." + key][:, i : i + 1]

    new = cfg.box.move(position, next_draw("offset"))[0]
    add = {
        "surfaces.position": new,
        "surfaces.velocity": next_draw("velocity"),
        "surfaces.material": next_draw("material"),
        "surfaces.active": torch.ones_like(next_draw("good")),
        "contact_spectrum": next_draw("touch"),
        "positive": next_draw("good"),
    }
    return {
        **fields,
        **{k: torch.cat([fields[k][:, 1:], v], 1) for k, v in add.items()},
    }


class Motor(Body):
    def __init__(self, cfg: Passage):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("directions", torch.cat([torch.zeros(1, 2), circle(8)]))

    def develop(self, layout, placement, genes, rng):
        result = {
            "position": placement["position"],
            "velocity": layout.zeros(2),
            "radius": layout.full(self.cfg.radius),
            "material": layout.zeros(self.cfg.channels),
            "last_touch": layout.zeros(self.cfg.channels),
            "feedback": layout.zeros(2),
            "fatigue": layout.zeros(),
            "balance": layout.zeros(),
        }
        if getattr(self.cfg, "measure_speed", False):
            result["impact"] = layout.zeros(2)
        return result

    def forward(self, body, actions, genes, rng):
        cfg = self.cfg
        choice = actions["motor"]
        throttle = choice.ne(0).to(body["velocity"].dtype)
        speed = cfg.thrust * (1 - cfg.fatigue * body["fatigue"])
        thrust = self.directions[choice] * speed[..., None]
        return {
            "velocity": cfg.inertia * body["velocity"] + (1 - cfg.inertia) * thrust,
            "effort": throttle,
        }


def motion_channels(cfg, material, relative, self_motion, present):
    """Pair an appearance with measured speed and a contact/presence indicator.

    Relative and self motion use the same axes. An affine calibration of the
    continuous reading is shared across vision and contact. There are no bins.
    """
    speed = (relative + self_motion).norm(dim=-1, keepdim=True)
    valid = present.unsqueeze(-1).to(material.dtype)
    calibrated = (speed - cfg.speed_zero) * (1 / cfg.speed_scale)
    return torch.cat((material, calibrated * valid, valid), -1)


class FieldOfView(Sensor):
    """Cast through every current surface. Position and plan stay in the habitat."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("directions", circle(cfg.rays))
        self.register_buffer("basis", torch.eye(2))

    def observe(self, fields, body):
        objects = Surfaces(
            *(fields["surfaces." + k] for k in Surfaces.__dataclass_fields__)
        )
        x = cast(
            self.cfg.box,
            objects,
            body["position"],
            body["velocity"],
            self.basis.expand(*body["position"].shape[:-1], 2, 2),
            self.directions,
            torch.full_like(body["radius"], self.cfg.reach),
        )
        visible, touch = x.material, body["last_touch"]
        if self.cfg.measure_speed:
            visible = motion_channels(
                self.cfg, visible, x.motion, body["velocity"].unsqueeze(-2), x.present
            )
            touch = motion_channels(
                self.cfg,
                touch,
                body["impact"],
                body["velocity"],
                body["feedback"].sum(-1) > 0,
            )
        return {
            "proximity": 1 - x.distance / self.cfg.reach,
            "present": x.present,
            "spectrum": visible,
            "motion": x.motion,
            "last_touch": touch,
            "feedback": body["feedback"],
            "fatigue": body["fatigue"],
            "velocity": body["velocity"],
        }

    def forward(self, state, group, rng):
        return self.observe(state.fields, state.groups[group].body)


def swept(box, rel, velocity):
    """Closest separation along two straight motions in one tick."""
    initial = box.displacement(rel)
    time = -(initial * velocity).sum(-1) / velocity.square().sum(-1).clamp_min(1e-12)
    return (initial + time.clamp(0, 1).unsqueeze(-1) * velocity).square().sum(-1)


def advance(cfg, fields, body, intent, tick):
    if tick >= cfg.steps:
        raise ValueError("The encounter sequence has ended")
    pos, vel = cfg.box.move(body["position"], intent["velocity"])
    delta = fields["surfaces.position"] - body["position"]
    relative = fields["surfaces.velocity"] - vel
    radius = body["radius"] + fields["surfaces.radius"]
    contact = fields["surfaces.active"] & (
        swept(cfg.box, delta, relative) <= radius.square()
    )
    positive = fields["positive"]
    if cfg.reverse and tick >= cfg.steps // 2:
        positive = ~positive
    effect = torch.stack([contact & positive, contact & ~positive], -1).to(pos.dtype)
    feedback = effect.sum(1, keepdim=True)
    tactile = (fields["contact_spectrum"] * contact.unsqueeze(-1)).sum(1, keepdim=True)
    tactile = tactile / feedback.sum(-1, keepdim=True).clamp_min(1)
    effort = intent["effort"]
    net = feedback[..., 0] - feedback[..., 1] - cfg.cost * effort
    body = {
        **body,
        "position": pos,
        "velocity": vel,
        "last_touch": tactile,
        "feedback": feedback,
        "balance": body["balance"] + net,
        "fatigue": 0.9 * body["fatigue"] + 0.1 * effort,
    }
    if cfg.measure_speed:
        # The local mechanical measurement is relative to the motion that
        # actually brought the body into contact. Mix simultaneous impulses.
        impact = (relative * contact.unsqueeze(-1)).sum(1, keepdim=True)
        body["impact"] = impact / feedback.sum(-1, keepdim=True).clamp_min(1)
    fields = {
        **fields,
        "surfaces.position": cfg.box.move(
            fields["surfaces.position"], fields["surfaces.velocity"]
        )[0],
        "surfaces.active": fields["surfaces.active"] & ~contact,
    }
    t = tick + 1
    if t < cfg.steps and not t % cfg.period:
        fields = release(cfg, fields, pos, t // cfg.period)
    return fields, body, {"net": net, "touch": feedback, "effort": effort}


class Encounters(Habitat):
    group = "subject"

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def start(self, layouts, rng):
        layout = layouts[self.group]
        data = plan(self.cfg, layout, rng)
        return Initial(
            start(self.cfg, data),
            {
                self.group: Founders(
                    layout.founders(), {"position": data["plan.origin"]}
                )
            },
        )

    def forward(self, state, intents, rng):
        pop = state.groups[self.group]
        fields, body, events = advance(
            self.cfg, state.fields, pop.body, intents[self.group], state.tick
        )
        return Resolution(fields, {self.group: Outcome(body, pop.alive, events=events)})


def build(cfg, controller, *, debug=False):
    world = Encounters(cfg)
    subject = Organism(1, FieldOfView(cfg), controller, Motor(cfg))
    return Engine(world, {world.group: subject}, debug=debug)
