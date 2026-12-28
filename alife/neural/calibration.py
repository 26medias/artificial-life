"""Private scale adaptation for a completed motor's feedback."""

from __future__ import annotations

import torch
from torch import nn


class RelativeFeedback(nn.Module):
    """Report signed outcomes relative to one individual's past magnitudes.

    Include the just-received outcome in the reference before division.
    For the first 'window' samples this is a running mean. Then freeze it
    or retain a fixed adaptation rate. A first decision is not a sample.
    Repertoire commits these updates only between completed motor bouts.
    """

    def __init__(self, rule, *, window=8, freeze=False):
        super().__init__()
        if type(window) is not int or window < 1 or type(freeze) is not bool:
            raise ValueError("Choose a positive sample count and a boolean freeze flag")
        self.rule = rule
        self.window, self.freeze = window, freeze
        self.gene_shapes = getattr(rule, "gene_shapes", {})

    def initial(self, layout, options):
        private = self.rule.initial(layout, options)
        if private.keys() & {"reference", "samples"}:
            raise ValueError("Calibration needs its own reference and sample count")
        return {
            **private,
            "reference": layout.zeros(),
            "samples": layout.zeros(dtype=torch.long),
        }

    def forward(self, memory, payoff, draw, *genes):
        inner = dict(memory)
        old = inner.pop("reference")
        count = inner.pop("samples")
        if payoff.shape != old.shape or count.shape != payoff.shape:
            raise ValueError("Need one reference per individual")
        has_meal = inner["experienced"]
        update = has_meal & (count < self.window) if self.freeze else has_meal
        samples = (count + has_meal.long()).clamp(max=self.window)
        step = (payoff.abs() - old) / samples.clamp(min=1).to(payoff.dtype)
        reference = torch.where(update, old + step, old)
        positive = reference > 0
        relative = torch.where(has_meal & positive, payoff, 0.0) / torch.where(
            positive, reference, 1.0
        )
        chosen, state, signals = self.rule(inner, relative, draw, *genes)
        return (
            chosen,
            {**state, "reference": reference, "samples": samples},
            {**signals, "reference": reference, "relative": relative},
        )
