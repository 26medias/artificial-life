"""Operate a binary motor using an optical field and private transition records."""

import torch
from torch import nn
from torch.nn import functional as F

from alife.core import Controller, Decision
from alife.neural.transitions import CircularMean, TraceSpec, TransitionField

DEFAULT = TraceSpec()


class Aperture(Controller):
    def __init__(self, rays, spec=DEFAULT, *, radius=0):
        super().__init__()
        if 2 * radius + 1 > rays:
            raise ValueError("The eye is narrower than the receptive field")
        self.rays = rays
        self.radius = radius
        self.field = TransitionField(spec, context=CircularMean(radius))
        self.motor = nn.Sequential(
            nn.Linear(spec.code + spec.values, spec.hidden),
            nn.Tanh(),
            nn.Linear(spec.hidden, 2),
        )

    def initial(self, layout, genes):
        return self.field.initial(layout, self.rays)

    def forward(self, observations, memory, genes, rng):
        code, recall, state, signals = self.field(observations["spectrum"], memory)
        local = self.motor(torch.cat((code, recall), dim=-1))
        attention = local[..., 0].softmax(-1)
        logit = (local[..., 1] * attention).sum(-1)
        probability = logit.sigmoid()
        draw = rng.uniform(*logit.shape, dtype=logit.dtype)
        chosen = draw < probability
        logp = F.logsigmoid(logit)
        logq = F.logsigmoid(-logit)
        return Decision(
            {"open": chosen},
            state,
            {
                **signals,
                # The reference learner uses a fixed, zero return baseline.
                "value": torch.zeros_like(logit),
                "probability": probability,
                "log_prob": torch.where(chosen, logp, logq),
                "entropy": -(probability * logp + (1 - probability) * logq),
                "attention": attention,
                "recall": recall,
            },
        )
