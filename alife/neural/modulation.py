"""Optional private control of how strongly older associations influence recall."""

from __future__ import annotations

import torch
from torch import nn

from alife.core import Controller, Decision, Layout

from .regulation import FittedKinetics, Kinetics, Regulator, reservoirs
from .sites import SiteBrain


class Modulator(nn.Module):
    """Regulate one scalar with direct outputs or leaky concentrations.

    Both types have the same inputs, parameter count and recurrent feedback.
    The change is the equation transforming secretion into concentration.
    """

    def __init__(self, width, kind, hidden=16):
        super().__init__()
        if kind == "leaky":
            kinetics = reservoirs(2)
        elif kind == "fitted":
            kinetics = FittedKinetics(reservoirs(2))
        elif kind == "direct":
            kinetics = Kinetics(torch.zeros(2), torch.ones(2))
        else:
            raise ValueError("Choose leaky, direct or fitted dynamics")
        self.kind = kind
        self.regulator = Regulator(width, hidden, kinetics, frames=3, period=1)
        self.readout = nn.Linear(2, 1)
        with torch.no_grad():
            self.readout.weight.copy_(torch.tensor([[4.0, -4.0]]))
            self.readout.bias.fill_(3.0)

    def initial(self, layout):
        return self.regulator.initial(layout)

    def forward(self, frame, state):
        new = self.regulator(frame, state)
        return self.readout(new["pool"]).sigmoid().squeeze(-1), new


class ModulatedSite(Controller):
    """Keep a SiteBrain fixed and add a separately trainable private pathway.

    The modulator cannot choose a site or change the measured feedback. Its only
    effect on the inner brain goes through the strength of existing records.
    """

    prefix = "modulation."

    def __init__(self, base: SiteBrain, kind: str):
        super().__init__()
        if not base.spec.weighted or base.spec.merge_rate != 1:
            raise ValueError("Use a weighted, immediate-update associative store")
        self.base = base.requires_grad_(False)
        self.spec = base.spec
        self.modulator = Modulator(self.spec.encode + 3 * self.spec.feedback, kind)

    def initial(self, layout, genes):
        state = self.base.initial(layout, genes)
        state.update(
            {self.prefix + k: v for k, v in self.modulator.initial(layout).items()}
        )
        return state

    def step(
        self,
        observations,
        memory,
        genes,
        *,
        draw=None,
        forced=None,
        intervention="intact",
        multiplier=None,
    ):
        obs = observations["feedback"]
        if intervention == "reset":
            layout = Layout(*obs.shape[:2], device=obs.device, dtype=obs.dtype)
            memory = self.initial(layout, genes)
            intervention = "intact"
        effect = obs * memory["experienced"].unsqueeze(-1)
        forecast = memory["forecast"]
        frame = torch.cat((memory["chosen"], forecast, effect, effect - forecast), -1)
        private = {
            k.removeprefix(self.prefix): v
            for k, v in memory.items()
            if k.startswith(self.prefix)
        }
        retention, next_private = self.modulator(frame, private)
        if multiplier is not None:
            if multiplier.shape != retention.shape:
                raise ValueError("Supply one intervention value per life")
            retention = multiplier.clamp(0, 1)
        strength = memory["strength"] * retention.unsqueeze(-1)
        result = self.base.step(
            observations,
            {**memory, "strength": strength},
            genes,
            draw=draw,
            forced=forced,
            intervention=intervention,
        )
        state = {self.prefix + k: v for k, v in next_private.items()}
        signals = {
            "retention": retention,
            "modulation": next_private["pool"],
            "modulation_drive": next_private["drive"],
        }
        return Decision(
            result.actions, {**result.memory, **state}, {**result.signals, **signals}
        )

    def forward(self, observations, memory, genes, rng):
        x = observations["sites"]
        draw = None if self.base.greedy else rng.uniform(*x.shape[:2], dtype=x.dtype)
        return self.step(
            observations, memory, genes, draw=draw, intervention=self.base.intervention
        )
