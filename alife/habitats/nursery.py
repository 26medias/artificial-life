"""Shared drifting materials, two private stores and overlapping generations."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from alife.core import Births, Engine, Initial, Organism, Outcome, Resolution
from alife.habitats import commons as c
from alife.habitats import visible_rivals as v
from alife.habitats.retina import CommunityEye

GROUP = v.GROUP
LAW = v.LAW
SCENE = replace(
    v.SCENE,
    replenish=0.20,
    life=c.Budget(
        founder_energy=16, capacity=24, mature=8, lifespan=128, birth_at=22, transfer=12
    ),
)


class Eye(CommunityEye):
    """Only the optical array, skin, intake and the body's own reserves."""

    def __init__(self, cfg, law, appearance):
        super().__init__(cfg, bodies=appearance)
        self.stores = law.stores

    def forward(self, state, group, rng):
        image = super().forward(state, group, rng)
        return {
            "spectrum": image["spectrum"],
            "last_touch": image["last_touch"],
            "feedback": image["feedback"],
            "internal": self.stores.sense(state.groups[group].body["reserves"]),
        }


class Nursery(c.Community):
    """Only accepted births change a parent's stores. Unused materials drift."""

    def __init__(self, cfg, law, founders):
        super().__init__(cfg, {GROUP: founders})
        if cfg.life.capacity != law.stores.capacity:
            raise ValueError("Match the reproductive budget and energy capacity")
        if cfg.cost:
            raise ValueError("This body pays only the basal energy cost")
        self.law = law

    def start(self, layouts, rng):
        setup = super().start(layouts, rng)
        cohort = setup.groups[GROUP]
        energy = cohort.placement["balance"]
        reserves = torch.stack(
            (energy, torch.full_like(energy, self.law.stores.strength)), -1
        )
        placement = {**cohort.placement, "reserves": reserves}
        return Initial(setup.fields, {GROUP: replace(cohort, placement=placement)})

    def births(self, body, eligible, rng):
        cfg, life = self.cfg, self.cfg.life
        if not life.reproduce:
            return None
        energy, tissue = body["reserves"].unbind(-1)
        angle = rng.uniform(*energy.shape, dtype=energy.dtype) * (2 * math.pi)
        origin = cfg.box.move(body["position"], cfg.dispersal * c.direction(angle))[0]
        endowment = torch.stack(
            (
                torch.full_like(energy, life.transfer),
                torch.full_like(tissue, self.law.stores.strength),
            ),
            -1,
        )
        return Births(
            eligible & (energy >= life.birth_at),
            {
                "position": origin,
                "material": body["material"],
                "reserves": endowment,
            },
            {"reserves": torch.stack((energy - life.transfer, tissue), -1)},
        )

    def forward(self, state, intents, rng):
        cfg, law, fields = self.cfg, self.law, state.fields
        pop, intent = state.groups[GROUP], intents[GROUP]
        body = pop.body
        start, velocity = body["position"], intent["velocity"]
        contact, eligible = c.contest(
            cfg.box,
            fields,
            start,
            velocity,
            body["radius"],
            pop.alive,
            rng.fork("contest"),
        )
        position = cfg.box.move(start, velocity)[0]
        count = contact.sum(-1)
        injury = (contact & ~fields["positive"][:, None]).sum(-1)
        touch = contact.to(start.dtype) @ fields["contact_spectrum"]
        touch = touch / count.clamp_min(1).unsqueeze(-1)
        stores, healthy = law.stores.settle(
            body["reserves"], pop.alive, law.food * count, law.damage * injury
        )
        survives = healthy & (pop.age + 1 < cfg.life.lifespan)
        current = {
            **body,
            "position": position,
            "velocity": velocity,
            "reserves": stores,
            "last_touch": touch,
            "feedback": torch.stack((count, injury), -1).to(start.dtype),
            "fatigue": 0.9 * body["fatigue"] + 0.1 * intent["effort"],
        }
        events = {
            "contact": contact,
            "meals": count,
            "injuries": injury,
            "missed": (eligible & ~contact).sum(-1),
            "after": stores,
        }
        mature = survives & (pop.age + 1 >= cfg.life.mature)
        births = self.births(current, mature, rng.fork("birth"))
        next_fields = c.renew(
            cfg,
            fields,
            contact.any(1),
            position,
            body["radius"],
            survives,
            rng.fork("renew"),
        )
        return Resolution(
            next_fields, {GROUP: Outcome(current, survives, births, events)}
        )


def build(
    controller,
    genome=None,
    *,
    cfg=SCENE,
    law=LAW,
    founders=12,
    capacity=16,
    appearance="visible",
    debug=False,
):
    residents = Organism(
        capacity, Eye(cfg, law, appearance), controller, v.Body(cfg), genome
    )
    return Engine(Nursery(cfg, law, founders), {GROUP: residents}, debug=debug)
