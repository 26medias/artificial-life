"""A sensory boundary for organisms using optical bands and private touch."""

from dataclasses import replace

import torch

from alife.core import Engine, Organism
from alife.habitats.commons import ContactEye
from alife.habitats.encounters import Encounters, FieldOfView, Motor


def bands_and_body(raw):
    """The same local measurements in individual and shared habitats."""
    return {
        k: raw[k] for k in ("spectrum", "last_touch", "feedback", "velocity", "fatigue")
    }


class CommunityEye(ContactEye):
    """The panorama includes the other residents' physical surfaces."""

    def __init__(self, cfg, *, bodies="visible"):
        super().__init__(cfg)
        if bodies not in ("visible", "dark", "transparent"):
            raise ValueError("Use visible, dark or transparent bodies")
        self.bodies = bodies

    def surfaces(self, state, group, rng):
        scene, exclude = super().surfaces(state, group, rng)
        if self.bodies == "visible":
            return scene, exclude
        # survey places all embodied groups before the habitat surfaces.
        # Darkness removes their reflectance while retaining occlusion.
        n = sum(p.uid.shape[1] for p in state.groups.values())
        name = "material" if self.bodies == "dark" else "active"
        value = getattr(scene, name)
        altered = torch.cat([torch.zeros_like(value[:, :n]), value[:, n:]], 1)
        return replace(scene, **{name: altered}), exclude

    def forward(self, state, group, rng):
        return bands_and_body(super().forward(state, group, rng))


class SpectralEye(FieldOfView):
    """Keep all directions. Range, object motion and presence stay inside the sensor."""

    def __init__(self, cfg):
        if cfg.measure_speed:
            raise ValueError("This body senses no direct optical or tactile speed")
        super().__init__(cfg)

    def observe(self, fields, body):
        return bands_and_body(super().observe(fields, body))


def build(cfg, controller, *, debug=False):
    world = Encounters(cfg)
    subject = Organism(1, SpectralEye(cfg), controller, Motor(cfg))
    return Engine(world, {world.group: subject}, debug=debug)
