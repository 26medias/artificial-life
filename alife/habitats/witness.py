"""An observer of two passive feeders receives a later offer on a new bearing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from alife.core import (
    Controller,
    Decision,
    Engine,
    Founders,
    Habitat,
    Initial,
    Organism,
    Outcome,
    Resolution,
    Sensor,
)
from alife.habitats.encounters import direction
from alife.spatial import Box, Surfaces, cast, circle, entry_time

OBSERVER = "observer"
FEEDERS = "feeders"
OPTICS = ("visible", "constant", "reverse", "unrelated", "rotated")
BOX = Box((6.0, 6.0), periodic=True)


@dataclass(frozen=True)
class Scene:
    rays: int = 64
    bands: int = 6
    noise: float = 0.025
    delay: int = 3
    background: int = 3
    lateral: float = 0.0

    def __post_init__(self):
        if (
            type(self.rays) is not int
            or self.rays < 12
            or type(self.bands) is not int
            or self.bands < 1
            or type(self.delay) is not int
            or self.delay < 0
            or type(self.background) is not int
            or self.background < 0
            or not 0 <= self.lateral <= 0.22
            or not math.isfinite(self.noise)
            or self.noise < 0
        ):
            raise ValueError("Invalid optical or contact arrangement")

    @property
    def offer(self):
        return 4 + self.delay

    @property
    def steps(self):
        return self.offer + 1


DEFAULT = Scene()


def arrange(cfg, layout, rng):
    w = layout.worlds

    def draw(key, *shape):
        return rng.fork(key).uniform(w, *shape, dtype=layout.dtype)

    def pigment(key, n):
        return 0.1 + 0.9 * draw(key, n, cfg.bands)

    angle = draw("first", 1) * math.tau
    other = angle + (0.75 + 0.5 * draw("separation", 1)) * math.pi
    rays = direction(torch.cat((angle, other), -1))
    offset = direction(torch.cat((angle, other), -1) + math.pi / 2)
    signs = torch.where(draw("offset", 2, 1) < 0.5, -1.0, 1.0)
    position = 0.67 * rays + cfg.lateral * signs * offset
    harm = draw("effect", 1) < 0.5
    return {
        "materials": pigment("materials", 2),
        "other": pigment("extra", 2),
        "coatings": pigment("coatings", 2),
        "receivers": 1.15 * rays,
        "incoming": position,
        "velocity": 0.20 * rays,
        "available": torch.ones_like(rays[..., 0], dtype=torch.bool),
        "background": pigment("background", cfg.background),
        "stems": 1.8 * direction(draw("positions", cfg.background) * math.tau),
        "harm": torch.cat((harm, ~harm), -1),
        "index": (draw("probe", 1) < 0.5).long(),
        "bearing": direction(draw("return", 1) * math.tau),
    }


def probe_material(fields):
    materials = fields["materials"]
    return materials.gather(
        1, fields["index"].unsqueeze(-1).expand(-1, -1, materials.shape[-1])
    )


def layer(position, radius, material, active=None):
    plane = position[..., 0]
    if active is None:
        active = torch.ones_like(plane, dtype=torch.bool)
    return Surfaces(
        position,
        torch.zeros_like(position),
        torch.full_like(plane, radius),
        material,
        active,
    )


def surfaces(fields, integrity, mode):
    """Apply interventions to the light field without changing physical damage."""
    position = fields["receivers"]
    if mode == "constant":
        integrity = torch.ones_like(integrity)
    elif mode == "reverse":
        integrity = integrity.flip(1)
    elif mode == "rotated":
        x, y = position.unbind(-1)
        position = torch.stack((-y, x), -1)
    incoming = fields["other" if mode == "unrelated" else "materials"]
    return Surfaces.join(
        layer(fields["incoming"], 0.105, incoming, fields["available"]),
        layer(position, 0.14, fields["coatings"] * integrity.unsqueeze(-1)),
        layer(fields["stems"], 0.10, fields["background"]),
    )


class Eye(Sensor):
    """Sample the complete panorama. No object or body channel reaches the brain."""

    def __init__(self, cfg=DEFAULT, mode="visible", *, stride=1):
        super().__init__()
        if mode not in OPTICS:
            raise ValueError("Unknown optical treatment")
        if type(stride) is not int or math.gcd(stride, cfg.rays) != 1:
            raise ValueError("Each receptor must still be sampled once")
        self.cfg, self.mode = cfg, mode
        order = None if stride == 1 else (torch.arange(cfg.rays) * stride) % cfg.rays
        self.register_buffer("order", order)
        self.register_buffer("axes", torch.eye(2))
        self.register_buffer("rays", circle(cfg.rays))
        self.register_buffer("reach", torch.tensor(2.2))

    def forward(self, state, group, rng):
        values = self.image(state, rng)
        if self.order is not None:
            values = values.index_select(-2, self.order)
        return {"spectrum": values}

    def image(self, state, rng):
        cfg, fields = self.cfg, state.fields
        w = state.worlds
        noise = rng.normal(w, 1, cfg.rays, cfg.bands, dtype=self.rays.dtype)
        if 4 <= state.tick < cfg.offer:
            return noise * cfg.noise
        if state.tick < 4:
            integrity = state.groups[FEEDERS].body["integrity"]
            mode = "visible" if self.mode == "rotated" and state.tick < 2 else self.mode
            scene = surfaces(fields, integrity, mode)
        elif state.tick == cfg.offer:
            scene = layer(0.32 * fields["bearing"], 0.105, probe_material(fields))
        else:
            raise ValueError("Observation period is over")
        origin = torch.zeros_like(fields["bearing"])
        light = cast(
            BOX,
            scene,
            origin,
            origin,
            self.axes.expand(w, 1, 2, 2),
            self.rays,
            self.reach,
        )
        return light.material + cfg.noise * noise


class Tissue(Sensor):
    def forward(self, state, group, rng):
        return {"integrity": state.groups[group].body["integrity"]}


class Passive(Controller):
    def forward(self, observations, memory, genes, rng):
        return Decision(
            {"open": torch.ones_like(observations["integrity"], dtype=torch.bool)}
        )


class Exposure(Habitat):
    """The observer can take only a surface that physically reaches its aperture."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("contact", torch.tensor(0.105 + 0.14))
        self.register_buffer("aperture", torch.tensor(0.105 + 0.09))

    def start(self, layouts, rng):
        feeders = layouts[FEEDERS]
        subject = layouts[OBSERVER]
        if feeders.slots != 2 or subject.slots != 1:
            raise ValueError("Use two passive feeders and one observer")
        return Initial(
            arrange(self.cfg, subject, rng),
            {
                FEEDERS: Founders(feeders.founders(), {"integrity": feeders.full(1.0)}),
                OBSERVER: Founders(subject.founders(), {"balance": subject.zeros()}),
            },
        )

    def forward(self, state, intents, rng):
        if state.tick > self.cfg.offer:
            raise ValueError("Contact period is over")
        f = state.fields
        feeders = state.groups[FEEDERS]
        subject = state.groups[OBSERVER]
        integrity = feeders.body["integrity"]
        touch = torch.zeros_like(feeders.alive)
        if state.tick < 4:
            # Paths remain disjoint and at least .67 from the aperture.
            hit = entry_time(
                BOX, f["incoming"] - f["receivers"], f["velocity"], self.contact
            ).isfinite()
            touch = hit & f["available"] & intents[FEEDERS]["open"]
            f = {
                **f,
                "incoming": f["incoming"] + f["velocity"],
                "available": f["available"] & ~touch,
            }
        damage = 0.8 * (touch & f["harm"]).to(integrity.dtype)
        balance = subject.body["balance"]
        take = torch.zeros_like(subject.alive)
        if state.tick == self.cfg.offer:
            motion = f["bearing"]
            hit = entry_time(
                BOX, 0.32 * motion, -0.20 * motion, self.aperture
            ).isfinite()
            take = hit & intents[OBSERVER]["open"]
        net = take.to(balance.dtype) * (1 - 2 * f["harm"].gather(1, f["index"]).long())
        return Resolution(
            f,
            {
                FEEDERS: Outcome(
                    {"integrity": integrity - damage},
                    feeders.alive,
                    events={"absorption": touch, "damage": damage},
                ),
                OBSERVER: Outcome(
                    {"balance": balance + net},
                    subject.alive,
                    events={"absorption": take, "net": net},
                ),
            },
        )


def build(actor, cfg=DEFAULT, *, mode="visible", debug=False, stride=1):
    return Engine(
        Exposure(cfg),
        {
            FEEDERS: Organism(2, Tissue(), Passive()),
            OBSERVER: Organism(1, Eye(cfg, mode, stride=stride), actor),
        },
        debug=debug,
    )
