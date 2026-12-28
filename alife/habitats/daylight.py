"""Independent optical and chemical inputs in a shared habitat with changing light."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt

import torch

from alife.core import Sensor
from alife.habitats.commons import Community, LivingMotor
from alife.habitats.retina import CommunityEye
from alife.habitats.trails import material_emission
from alife.habitats.vapor import Deposits, sample_odor
from alife.spatial import circle
from alife.spatial.transport import Plume


@dataclass(frozen=True)
class Cycle:
    day: int = 48
    night: int = 48

    def __post_init__(self):
        if (
            any(type(i) is not int or i < 0 for i in (self.day, self.night))
            or self.period < 1
        ):
            raise ValueError(
                "Use nonnegative light and dark durations with a nonzero period"
            )

    @property
    def period(self):
        return self.day + self.night

    def lit(self, tick):
        return tick % self.period < self.day


class EmittingCommunity(Community):
    """Each material and each living body contributes to the common field.

    Retain the position and amount of earlier releases independently of the
    current occupant of a slot. A body can encounter its own previous trace.
    """

    def __init__(self, cfg, founders, chemistry, *, emission: float):
        super().__init__(cfg, founders)
        if not isfinite(emission) or emission < 0:
            raise ValueError("Use a finite nonnegative emission rate")
        self.emission = emission
        self.deposits = Deposits(cfg, chemistry)

    def start(self, layouts, rng):
        initial = super().start(layouts, rng)
        slots = sum(layout.slots for layout in layouts.values()) if self.emission else 0
        return replace(initial, fields=self.deposits.empty(initial.fields, extra=slots))

    def forward(self, state, intents, rng):
        advanced = super().forward(state, intents, rng)
        extra = None
        if self.emission:
            c = self.deposits.chemistry
            groups = list(state.groups.values())
            pos = torch.cat([g.body["position"] for g in groups], 1)
            active = torch.cat([g.alive for g in groups], 1)
            material = torch.cat([g.body["material"] for g in groups], 1)
            release = self.emission * material_emission(
                material, c.compounds, c.contrast
            )
            extra = (pos, active.unsqueeze(-1) * release)
        fields = self.deposits.update(state.fields, advanced.fields, extra=extra)
        return replace(advanced, fields=fields)


class WiredMotor(LivingMotor):
    """A fresh permutation of the chemical receptor outputs at every birth."""

    def __init__(self, cfg, compounds):
        super().__init__(cfg)
        if type(compounds) is not int or compounds < 2:
            raise ValueError("Use two or more chemical channels")
        self.compounds = compounds

    def develop(self, layout, placement, genes, rng):
        body = super().develop(layout, placement, genes, rng)
        draws = rng.fork("wiring").uniform(*layout.shape, self.compounds)
        return {**body, "wiring": draws.argsort(-1)}


class Daylight(Sensor):
    """Always sense the mixed plume, with an additional spectral image in light."""

    def __init__(self, cfg, chemistry, cycle=Cycle()):
        super().__init__()
        if 4 * sqrt(2 * chemistry.diffusivity * chemistry.releases) > 0.5 * min(
            cfg.box.lengths
        ):
            raise ValueError("Plume extends beyond a unique periodic image")
        self.cycle = cycle
        self.eye = CommunityEye(cfg)
        self.plume = Plume(cfg.box, chemistry.diffusivity, chemistry.loss)
        self.sensitivity = chemistry.sensitivity
        self.register_buffer("directions", circle(chemistry.sites))

    def forward(self, state, group, rng):
        body = state.groups[group].body
        readings = {
            "odor": sample_odor(
                state.fields,
                body,
                self.plume,
                self.directions,
                self.sensitivity,
                body["wiring"],
            ),
            **{k: body[k] for k in ("feedback", "velocity", "fatigue")},
        }
        if self.cycle.lit(state.tick):
            readings["light"] = self.eye(state, group, rng)["spectrum"]
        return readings
