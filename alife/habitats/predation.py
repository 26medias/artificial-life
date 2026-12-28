"""Optical pursuit with independent bodies on both sides of a contact."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.core import Founders, Initial, Outcome, Resolution
from alife.habitats.pursuit import Arena, Pursuit, draws, propel


def hunter_body(cfg: Arena):
    """HeadingBody dimensions for the other side of the encounter."""
    return replace(
        cfg,
        speed=cfg.hazard_speed,
        turn=cfg.hazard_turn,
        radius=cfg.hazard_radius,
        reach=cfg.detection,
    )


def contact(box, bodies, hunter, alive, ready):
    """Capture at most one touching body. Ties go to the lower slot."""
    delta = box.displacement(bodies["position"] - hunter["position"])
    squared = delta.square().sum(-1)
    touch = squared <= (bodies["radius"] + hunter["radius"]).square()
    eligible = alive & touch & ready[:, None]
    nearest = squared.masked_fill(~eligible, torch.inf).argmin(-1, keepdim=True)
    return eligible & (nearest == torch.arange(alive.shape[1], device=alive.device))


class Predation(Pursuit):
    """The hunter is an organism, with its own optics, genome and steering."""

    hunter = "hunter"

    def __init__(self, cfg: Arena, *, replicas=None):
        super().__init__(cfg, replicas=replicas)
        if not cfg.threat or cfg.interference != 0:
            raise ValueError("Optical pursuit requires a hunter and direct contact")
        hunter_body(cfg)

    def start(self, layouts, rng):
        if set(layouts) != {self.name, self.hunter} or layouts[self.hunter].slots != 1:
            raise ValueError("One cohort and a single hunter are required")
        # Preserve starting positions and headings from the one-sided assay.
        scene = super().start(layouts, rng)
        fields = scene.fields
        hunter = Founders(
            layouts[self.hunter].founders(),
            {
                "position": fields["surfaces.position"],
                "heading": fields["facing"][:, None],
            },
        )
        return Initial(
            {k: fields[k] for k in ("recovery", "attempt")},
            {self.name: scene.groups[self.name], self.hunter: hunter},
        )

    def disturbances(self, layout, rng):
        a = draws(rng.fork("motor"), layout, self.replicas, layout.slots, normal=True)
        b = draws(rng.fork("pursuit"), layout, self.replicas, normal=True)
        return a, b[:, None]

    def forward(self, state, intents, rng):
        p = state.groups[self.name]
        layout = p.layout(p.body["position"].dtype)
        return self.advance(state, intents, *self.disturbances(layout, rng))

    def advance(self, state, intents, motor, pursuit):
        """Resolve simultaneous movements after each side has chosen its turn."""
        cfg = self.cfg
        box = cfg.box
        p = state.groups[self.name]
        h = state.groups[self.hunter]
        body = propel(
            box,
            p,
            intents[self.name]["rotate"] + cfg.noise * motor,
            cfg.speed,
            corrections=cfg.projection_steps if cfg.collisions else 0,
        )
        large = propel(
            box,
            h,
            intents[self.hunter]["rotate"] + 0.04 * pursuit,
            cfg.hazard_speed,
        )
        remaining = state.fields["recovery"]
        caught = contact(box, body, large, p.alive, (remaining == 0) & h.alive[:, 0])
        hit = caught.any(-1)
        fields = {
            "recovery": torch.where(hit, cfg.cooldown, (remaining - 1).clamp_min(0)),
            "attempt": hit,
        }
        survives = p.alive & ~caught if cfg.lethal else p.alive
        return Resolution(
            fields,
            {
                self.name: Outcome(body, survives, events={"caught": caught}),
                self.hunter: Outcome(large, h.alive, events={"contact": hit[:, None]}),
            },
        )
