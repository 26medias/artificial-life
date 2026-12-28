"""Neural regulation of how contact records and private scores persist."""

from __future__ import annotations

import copy

import torch
from torch import nn

from alife.core import select
from alife.neural.evidence import PredictiveMemory
from alife.neural.regulation import Kinetics, Regulator, reservoirs


class Retention(nn.Module):
    """Two contact-clock retentions supplied separately for each body."""

    inherited_inputs = ("retention",)

    def __init__(self, source: PredictiveMemory):
        super().__init__()
        self.base = copy.deepcopy(source).requires_grad_(False)
        self.spec = source.spec

    def initial(self, layout):
        return {
            **self.base.initial(layout),
            "strength": layout.zeros(self.spec.count),
        }

    def forward(self, signal, memory, *, fixed=False):
        return self.base(signal, memory, fixed=fixed)

    @staticmethod
    def update(memory, event, state, rates):
        if rates.shape != (*event.valid.shape, 2):
            raise ValueError("Supply two retention multipliers per slot")
        retain = select(event.valid, rates.clamp(0, 1), 1)
        # Apply score retention after incorporating the contact's score.
        # A zero resets the mixture to equal confidence going forward.
        state["scores"] = state["scores"] * retain[..., 1:]
        older = memory["strength"][..., :-1] * retain[..., :1]
        state["strength"] = select(
            event.valid,
            torch.cat((torch.ones_like(retain[..., :1]), older), -1),
            memory["strength"],
        )
        return retain

    def write(self, memory, signal, outcome, active, *, retention):
        event = self.base.assess(memory, signal, outcome, active)
        state = self.base.remember(memory, event)
        self.update(memory, event, state, retention)
        return state


class Revision(Retention):
    """Keep two kinds of evidence for independently variable lengths of time.

    The clock counts experienced contacts. Unobserved events and inactive
    slots leave all memories and concentrations unchanged. The regulator
    cannot write a new event, choose a head or specify an outcome.
    """

    prefix = "revision."
    inherited_inputs = ()

    def __init__(
        self, source: PredictiveMemory, *, kind="leaky", tied=False, hidden=24
    ):
        super().__init__(source)
        spec = self.spec
        self.kind = kind
        self.tied = tied
        self.intervention = None
        if kind == "leaky":
            kinetics = reservoirs(4)
        elif kind == "direct":
            kinetics = Kinetics(torch.zeros(4), torch.ones(4))
        else:
            raise ValueError("Unknown concentration dynamics")
        # One sensory code, prediction, support, weight and score per head,
        # plus the measured outcome and the mixture's absolute prediction error.
        width = spec.heads * (spec.width + spec.outcomes + 3) + 2 * spec.outcomes
        self.regulator = Regulator(width, hidden, kinetics, frames=3, period=1)
        self.readout = nn.Linear(4, 2)
        with torch.no_grad():
            self.readout.bias.fill_(2.0)

    def initial(self, layout):
        return {
            **super().initial(layout),
            **{self.prefix + k: v for k, v in self.regulator.initial(layout).items()},
        }

    def step(self, memory, signal, outcome, active, *, override=None):
        """Advance one contact. An intervention can replace the retention pair.

        Supply two fractions per slot or a function of the proposed fractions,
        prediction and outcome. The function sees only the tactile estimate
        made before the write and the effect that the body has experienced.
        """
        event = self.base.assess(memory, signal, outcome, active)
        state = self.base.remember(memory, event)
        weights = memory["scores"].softmax(-1)
        predicted = (event.prediction * weights.unsqueeze(-1)).sum(-2)
        frame = torch.cat(
            (
                event.code.flatten(-3),
                event.prediction.flatten(-2),
                event.support.squeeze(-1),
                weights,
                event.quality,
                event.value,
                (event.value - predicted).abs(),
            ),
            -1,
        )
        before = {
            k.removeprefix(self.prefix): v
            for k, v in memory.items()
            if k.startswith(self.prefix)
        }
        new = self.regulator(frame, before)
        for k, v in new.items():
            state[self.prefix + k] = select(event.valid, v, before[k])
        raw = self.readout(new["pool"])
        if self.tied:
            raw = raw.mean(-1, keepdim=True).expand_as(raw)
        proposed = raw.sigmoid()
        if callable(override):
            override = override(proposed, predicted, event.value)
        rates = proposed if override is None else override
        retain = self.update(memory, event, state, rates)
        return state, {
            "retention": retain,
            "proposed": proposed,
            "prediction": predicted,
            "pool": state[self.prefix + "pool"],
            "drive": state[self.prefix + "drive"],
        }

    def write(self, memory, signal, outcome, active):
        return self.step(memory, signal, outcome, active, override=self.intervention)[0]
