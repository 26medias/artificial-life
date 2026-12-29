"""A shared, replenishing habitat for continuous contact and competition.

Each moving surface can be intercepted once. No launches aim at bodies. All
populations share the physical interaction and the panorama. Bodies are soft
and may overlap one another. Only the suspended materials have contact effects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from alife.core import (
    Births,
    Engine,
    Founders,
    Habitat,
    Initial,
    Organism,
    Outcome,
    Resolution,
    gather,
    select,
)
from alife.spatial import Box, circle, entry_time, normalize
from alife.spatial.sensors import Panorama

from .encounters import Motor, direction
from .resource import Budget


@dataclass(frozen=True)
class Commons:
    side: float = 4.0
    surfaces: int = 40
    materials: int = 4
    channels: int = 6
    radius: float = 0.085
    disc: float = 0.115
    rays: int = 32
    reach: float = 1.35
    slow: float = 0.075
    fast: float = 0.135
    optical_noise: float = 0.035
    replenish: float = 0.04
    turnover: float = 0.0125
    predictable: bool = True
    thrust: float = 0.065
    inertia: float = 0.0
    fatigue: float = 0.0
    basal: float = 0.008
    cost: float = 0.004
    upkeep: float = 0.0008
    resilience: float = 5.5
    recovery: float = 0.026
    dispersal: float = 0.3
    life: Budget = Budget(
        founder_energy=2.0,
        capacity=6.0,
        mature=25,
        lifespan=250,
        birth_at=4.0,
        transfer=2.0,
    )

    def __post_init__(self):
        if (
            min(self.surfaces, self.materials, self.channels, self.rays) < 1
            or self.materials % 2
        ):
            raise ValueError("Positive dimensions and an even material count required")
        if (
            min(
                self.radius,
                self.disc,
                self.thrust,
                self.side,
                self.reach,
                self.resilience,
            )
            <= 0
        ):
            raise ValueError("Invalid size, health or motor range")
        if (
            min(
                self.slow,
                self.optical_noise,
                self.basal,
                self.cost,
                self.upkeep,
                self.recovery,
                self.dispersal,
            )
            < 0
            or self.fast < self.slow
        ):
            raise ValueError("Negative rate or invalid speed interval")
        if self.inertia == 1 or any(
            not 0 <= x <= 1
            for x in (self.inertia, self.fatigue, self.replenish, self.turnover)
        ):
            raise ValueError("Invalid fraction")
        if (
            max(
                self.reach + max(self.disc, self.radius),
                self.fast + self.thrust + self.radius + self.disc,
            )
            >= self.side / 2
        ):
            raise ValueError("Nearest periodic image insufficient")

    @property
    def box(self):
        return Box((self.side, self.side), True)


class ContactEye(Panorama):
    """Every active surface, including other bodies, before any attention."""

    def __init__(self, cfg):
        super().__init__(cfg.box, circle(cfg.rays), cfg.reach)

    def forward(self, state, group, rng):
        image = super().forward(state, group, rng)
        body = state.groups[group].body
        return {
            "proximity": image["proximity"],
            "present": image["present"],
            "spectrum": image["material"],
            "motion": image["motion"],
            **{k: body[k] for k in ("last_touch", "feedback", "fatigue", "velocity")},
        }


class LivingMotor(Motor):
    def develop(self, layout, placement, genes, rng):
        return {
            **super().develop(layout, placement, genes, rng),
            "material": placement["material"],
            "balance": placement["balance"],
            "health": layout.full(self.cfg.resilience),
        }

    def forward(self, body, actions, genes, rng):
        intent = super().forward(body, actions, genes, rng)
        maintenance = torch.zeros_like(intent["effort"])
        if "memory_capacity" in genes:
            maintenance = self.cfg.upkeep * genes["memory_capacity"].to(
                maintenance.dtype
            )
        return {**intent, "maintenance": maintenance}


def contest(box, fields, position, velocity, radius, alive, rng):
    """Exclusive swept contact per surface with a lottery only for exact ties."""
    time = entry_time(
        box,
        fields["surfaces.position"][:, None] - position[:, :, None],
        fields["surfaces.velocity"][:, None] - velocity[:, :, None],
        fields["surfaces.radius"][:, None] + radius[:, :, None],
    )
    eligible = alive[..., None] & fields["surfaces.active"][:, None] & time.isfinite()
    tied = eligible & (
        time == time.masked_fill(~eligible, torch.inf).amin(1, keepdim=True)
    )
    rank = rng.uniform(*time.shape)
    winner = rank.masked_fill(~tied, -1).argmax(1, keepdim=True)
    return torch.zeros_like(tied).scatter_(1, winner, tied.gather(1, winner)), eligible


def sample(cfg, catalog, rng):
    """Candidates for all slots, independent of previous contact and position."""
    w = catalog["spectra"].shape[0]
    n = cfg.surfaces
    dtype = catalog["spectra"].dtype
    draw = rng.uniform(w, n, 6, dtype=dtype)
    choice = (draw[..., 0] * cfg.materials).long()
    touch = gather(catalog["spectra"], choice)
    positive = (
        gather(catalog["effects"], choice) if cfg.predictable else draw[..., 1] < 0.5
    )
    speed = cfg.slow + (cfg.fast - cfg.slow) * draw[..., 2:3]
    return {
        "surfaces.position": cfg.side * draw[..., 4:],
        "surfaces.velocity": speed * direction(2 * math.pi * draw[..., 3]),
        "surfaces.material": touch
        + cfg.optical_noise * rng.normal(*touch.shape, dtype=dtype),
        "contact_spectrum": touch,
        "positive": positive,
    }


def clear(box, candidate, disc, position, radius, alive):
    delta = box.displacement(candidate[:, None] - position[:, :, None])
    inside = delta.square().sum(-1) <= (radius[..., None] + disc).square()
    return ~(inside & alive[..., None]).any(1)


def renew(cfg, fields, consumed, position, radius, alive, rng):
    """Remove used/expired items. Refill only slots empty before the step."""
    active = fields["surfaces.active"]
    trial = rng.fork("turnover").uniform(*active.shape)
    moving = cfg.box.move(fields["surfaces.position"], fields["surfaces.velocity"])[0]
    kept = active & ~consumed & (trial >= cfg.turnover)
    new = sample(cfg, fields, rng.fork("sample"))
    empty = clear(cfg.box, new["surfaces.position"], cfg.disc, position, radius, alive)
    release = ~active & (trial < cfg.replenish) & empty
    moved = {**fields, "surfaces.position": moving}
    return {
        **fields,
        **{k: select(release, v, moved[k]) for k, v in new.items()},
        "surfaces.active": kept | release,
    }


def metabolism(cfg, pop, intent, position, touch, feedback, rng):
    """Energy and injury are distinct. An accepted birth transfers energy."""
    life = cfg.life
    gain, harm = feedback.unbind(-1)
    health = (pop.body["health"] + cfg.recovery).clamp_max(cfg.resilience) - harm
    expenditure = cfg.basal + cfg.cost * intent["effort"] + intent["maintenance"]
    available = pop.body["balance"] + gain
    balance = (available - expenditure).clamp(0, life.capacity)
    starved = balance <= 0
    injured = health <= 0
    expired = pop.age + 1 >= life.lifespan
    alive = pop.alive & ~starved & ~injured & ~expired
    body = {
        **pop.body,
        "position": position,
        "velocity": intent["velocity"],
        "last_touch": touch,
        "feedback": feedback,
        "fatigue": 0.9 * pop.body["fatigue"] + 0.1 * intent["effort"],
        "balance": balance,
        "health": health,
    }
    births = None
    if life.reproduce:
        ready = alive & (balance >= life.birth_at) & (pop.age + 1 >= life.mature)
        angle = rng.uniform(*balance.shape, dtype=position.dtype) * (2 * math.pi)
        birth = cfg.box.move(position, cfg.dispersal * direction(angle))[0]
        births = Births(
            ready,
            {
                "position": birth,
                "material": body["material"],
                "balance": torch.full_like(balance, life.transfer),
            },
            {"balance": balance - life.transfer},
        )
    return Outcome(
        body,
        alive,
        births,
        {
            "touch": feedback,
            "effort": intent["effort"],
            "maintenance": intent["maintenance"],
            "spent": torch.minimum(expenditure, available),
            "lost": available - select(alive, balance),
            "starved": starved,
            "injured": injured,
            "expired": expired,
        },
    )


class Community(Habitat):
    def __init__(self, cfg, founders):
        super().__init__()
        self.cfg = cfg
        self.founders = founders

    def consequences(self, state):
        """Actual contact effects. Sensors receive only physical measurements."""
        return state.fields["positive"]

    def catalog(self, layout, rng):
        """Draw the materials once, independently of placements and motion."""
        cfg, w = self.cfg, layout.worlds
        return {
            "spectra": normalize(
                rng.fork("spectra").normal(
                    w, cfg.materials, cfg.channels, dtype=layout.dtype
                )
            ),
            "effects": rng.fork("effects").uniform(w, cfg.materials).argsort(-1)
            < cfg.materials // 2,
        }

    def start(self, layouts, rng):
        if self.founders.keys() != layouts.keys():
            raise ValueError("Declare initial counts for each population")
        cfg = self.cfg
        layout = next(iter(layouts.values()))
        w = layout.worlds
        groups = {}
        for key in sorted(layouts):
            current = layouts[key]
            draw = rng.fork("placements").fork(key)
            coating = normalize(draw.normal(w, 1, cfg.channels, dtype=current.dtype))
            groups[key] = Founders(
                current.founders(self.founders[key]),
                {
                    "position": cfg.side
                    * draw.uniform(*current.shape, 2, dtype=current.dtype),
                    "material": coating.expand(-1, current.slots, -1),
                    "balance": current.full(cfg.life.founder_energy),
                },
            )
        catalog = self.catalog(layout, rng)
        new = sample(cfg, catalog, rng.fork("sample"))
        position = torch.cat([p.placement["position"] for p in groups.values()], 1)
        alive = torch.cat([p.active for p in groups.values()], 1)
        active = clear(
            cfg.box,
            new["surfaces.position"],
            cfg.disc,
            position,
            position.new_full(alive.shape, cfg.radius),
            alive,
        )
        return Initial(
            {
                **catalog,
                **new,
                "surfaces.radius": position.new_full(active.shape, cfg.disc),
                "surfaces.active": active,
            },
            groups,
        )

    def forward(self, state, intents, rng):
        cfg, f = self.cfg, state.fields
        keys = sorted(state.groups)
        pops = [state.groups[k] for k in keys]
        start = torch.cat([p.body["position"] for p in pops], 1)
        radius = torch.cat([p.body["radius"] for p in pops], 1)
        alive = torch.cat([p.alive for p in pops], 1)
        speed = torch.cat([intents[k]["velocity"] for k in keys], 1)
        contact, eligible = contest(
            cfg.box, f, start, speed, radius, alive, rng.fork("contest")
        )
        counts = contact.to(start.dtype)
        positive = self.consequences(state)
        signs = torch.stack((positive, ~positive), -1).to(start.dtype)
        feedback = counts @ signs
        touch = (counts @ f["contact_spectrum"]) / feedback.sum(
            -1, keepdim=True
        ).clamp_min(1)
        position = cfg.box.move(start, speed)[0]
        results = {}
        offset = 0
        for key in keys:
            pop = state.groups[key]
            n = pop.uid.shape[1]
            sl = slice(offset, offset + n)
            outcome = metabolism(
                cfg,
                pop,
                intents[key],
                position[:, sl],
                touch[:, sl],
                feedback[:, sl],
                rng.fork("birth").fork(key),
            )
            outcome.events["missed"] = (eligible[:, sl] & ~contact[:, sl]).sum(-1)
            if "impact" in pop.body:
                # The skin measures relative motion at the actual contact.
                touched = counts[:, sl]
                num = touched.sum(-1, keepdim=True)
                motion = (touched @ f["surfaces.velocity"]) / num.clamp_min(1)
                outcome.body["impact"] = select(num > 0, motion - speed[:, sl])
            results[key] = outcome
            offset += n
        survive = torch.cat([results[k].survives for k in keys], 1)
        fields = renew(
            cfg, f, contact.any(1), position, radius, survive, rng.fork("renew")
        )
        return Resolution(fields, results)


def build(cfg, controller, genome=None, *, capacity=18, founders=9, debug=False):
    world = Community(cfg, {"residents": founders})
    group = Organism(capacity, ContactEye(cfg), controller, LivingMotor(cfg), genome)
    return Engine(world, {"residents": group}, debug=debug)
