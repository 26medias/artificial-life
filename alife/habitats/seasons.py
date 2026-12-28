"""Reproducing groups in a drifting field whose contact effects can change."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from alife.core import Engine, Organism
from alife.habitats.commons import Commons, Community, ContactEye, LivingMotor
from alife.habitats.encounters import motion_channels


@dataclass(frozen=True)
class Season(Commons):
    interval: int = 128
    transition: str = "stable"
    measure_speed: bool = True
    speed_zero: float = 0.10
    speed_scale: float = 0.02

    def __post_init__(self):
        super().__post_init__()
        if (
            not self.predictable
            or self.fast <= self.slow
            or self.transition not in ("stable", "reverse", "switch")
            or type(self.interval) is not int
            or self.interval < 1
            or not math.isfinite(self.speed_zero)
            or not 0 < self.speed_scale < math.inf
        ):
            raise ValueError("Invalid timing, calibration or consequence rule")

    @property
    def feature_width(self):
        return self.channels + (2 if self.measure_speed else 0)


class MotionEye(ContactEye):
    """Calibrated optical and skin readings from the full physical scene."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

    def forward(self, state, group, rng):
        obs = super().forward(state, group, rng)
        if self.cfg.measure_speed:
            body = state.groups[group].body
            obs["spectrum"] = motion_channels(
                self.cfg,
                obs["spectrum"],
                obs["motion"],
                obs["velocity"].unsqueeze(-2),
                obs["present"],
            )
            obs["last_touch"] = motion_channels(
                self.cfg,
                obs["last_touch"],
                body["impact"],
                obs["velocity"],
                obs["feedback"].sum(-1) > 0,
            )
        return obs


class ChangingCommunity(Community):
    """The same worlds can change signs or alternate between two hidden rules."""

    def start(self, layouts, rng):
        initial = super().start(layouts, rng)
        fields = dict(initial.fields)
        n = next(iter(layouts.values())).worlds
        fields["speed_first"] = rng.fork("speed_first").uniform(n, 1) < 0.5
        fields["positive_above"] = rng.fork("positive_above").uniform(n, 1) < 0.5
        return replace(initial, fields=fields)

    def consequences(self, state):
        fields, cfg = state.fields, self.cfg
        odd = (state.tick // cfg.interval) % 2
        speed = fields["surfaces.velocity"].norm(dim=-1)
        above = speed > (cfg.fast + cfg.slow) * 0.5
        by_motion = above == fields["positive_above"]
        which = fields["speed_first"]
        if odd and cfg.transition == "switch":
            which = ~which
        positive = torch.where(which, by_motion, fields["positive"])
        if odd and cfg.transition == "reverse":
            positive = ~positive
        return positive


def build(cfg, controller, genome=None, *, capacity=18, founders=9, debug=False):
    world = ChangingCommunity(cfg, {"residents": founders})
    group = Organism(capacity, MotionEye(cfg), controller, LivingMotor(cfg), genome)
    return Engine(world, {"residents": group}, debug=debug)
