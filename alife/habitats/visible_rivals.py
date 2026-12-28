"""Multiple foragers on drifting finite supplies with independent optical controls."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.core import Engine, Initial, Organism, Outcome, Resolution
from alife.habitats import commons as c
from alife.habitats import risk
from alife.habitats.retina import CommunityEye

GROUP = "residents"
LAW = risk.ContactLaw()
FIELDS = ("shared", "private")
APPEARANCE = ("visible", "dark", "transparent")
SCENE = c.Commons(
    side=5.2,
    surfaces=36,
    rays=64,
    reach=2.2,
    slow=0.105,
    fast=0.155,
    replenish=0,
    turnover=0,
    cost=0,
)


class Body(risk.Body):
    def develop(self, layout, placement, genes, rng):
        return {
            **super().develop(layout, placement, genes, rng),
            "material": placement["material"],
        }


class Eye(CommunityEye):
    """A depleted copy cannot hide a more distant object from its owner."""

    def __init__(self, cfg, law, appearance):
        super().__init__(cfg, bodies=appearance)
        self.law = law

    def availability(self, state, group, objects):
        available = state.fields["available"]
        # Survey concatenates bodies then environmental surfaces.
        n = objects.position.shape[1] - available.shape[-1]
        return torch.cat(
            (torch.ones_like(available[..., :1]).expand(-1, -1, n), available), -1
        )

    def forward(self, state, group, rng):
        image = super().forward(state, group, rng)
        reserves = state.groups[group].body["reserves"]
        return {
            "spectrum": image["spectrum"],
            "last_touch": image["last_touch"],
            "feedback": image["feedback"],
            "internal": self.law.stores.sense(reserves),
        }


class Field(c.Community):
    """Every body can consume a surface at most once.

    Under shared consumption, entry time decides who gets there first.
    Under private consumption only the organism's own copy disappears.
    Others can still use a surface depleted by the observer.
    """

    def __init__(self, cfg, law, founders, supply):
        super().__init__(cfg, {GROUP: founders})
        if cfg.replenish or cfg.turnover or supply not in FIELDS:
            raise ValueError("Select a finite shared or private supply")
        self.law, self.supply = law, supply

    def start(self, layouts, rng):
        setup = super().start(layouts, rng)
        layout = layouts[GROUP]
        residents = setup.groups[GROUP]
        stores = self.law.initial(layout, rng.fork("reserves"))
        placed = replace(
            residents, placement={**residents.placement, "reserves": stores}
        )
        initial = setup.fields["surfaces.active"]
        copies = initial.unsqueeze(1).expand(-1, layout.slots, -1).clone()
        return Initial({**setup.fields, "available": copies}, {GROUP: placed})

    def forward(self, state, intents, rng):
        cfg, law = self.cfg, self.law
        fields, pop = state.fields, state.groups[GROUP]
        body = pop.body
        intent = intents[GROUP]
        velocity = intent["velocity"]
        start = body["position"]
        winners, eligible = c.contest(
            cfg.box,
            fields,
            start,
            velocity,
            body["radius"],
            pop.alive,
            rng.fork("contest"),
        )
        before = fields["available"]
        eligible = eligible & before
        if self.supply == "shared":
            contact = winners
            after = before & ~winners.any(1, keepdim=True)
        else:
            contact = eligible
            after = before & ~contact
        active = after.any(1)
        surface = cfg.box.move(
            fields["surfaces.position"], fields["surfaces.velocity"]
        )[0]
        new = {
            **fields,
            "surfaces.position": surface,
            "surfaces.active": active,
            "available": after,
        }
        position = cfg.box.move(start, velocity)[0]
        meals = contact.sum(-1)
        injury = (contact & ~fields["positive"][:, None]).sum(-1)
        feedback = torch.stack((meals, injury), -1).to(position.dtype)
        touch = contact.to(position.dtype) @ fields["contact_spectrum"]
        touch = touch / meals.clamp_min(1).unsqueeze(-1)
        reserves, survives = law.stores.settle(
            body["reserves"], pop.alive, law.food * meals, law.damage * injury
        )
        current = {
            **body,
            "position": position,
            "velocity": velocity,
            "reserves": reserves,
            "last_touch": touch,
            "feedback": feedback,
            "fatigue": 0.9 * body["fatigue"] + 0.1 * intent["effort"],
        }
        events = {
            "contact": contact,
            "missed": (eligible & ~contact).sum(-1),
            "meals": meals,
            "injuries": injury,
            "after": reserves,
        }
        return Resolution(new, {GROUP: Outcome(current, survives, events=events)})


def build(
    brain,
    *,
    cfg=SCENE,
    law=LAW,
    founders=8,
    supply="shared",
    appearance="visible",
    debug=False,
):
    field = Field(cfg, law, founders, supply)
    residents = Organism(founders, Eye(cfg, law, appearance), brain, Body(cfg))
    return Engine(field, {GROUP: residents}, debug=debug)
