"""Evaluate physical changes using concentrations at the time of action."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from alife.core import Channels


@dataclass(frozen=True)
class TransitionValue:
    previous: torch.Tensor
    current: torch.Tensor
    offset: torch.Tensor | None
    memory: Channels
    signals: Channels


class RegulatedChange(nn.Module):
    """A heritable linear map from changes in a private signal to outcome weights.

    The shared brain stores its last output in a named vector (e.g. "pool").
    At the next decision that output and its predecessor refer to the choice
    whose consequences just arrived. Use one set of weights for both sides
    of the physical transition. A change of weights alone then has no value.
    """

    def __init__(
        self, levels, matrix, *, offset=None, context="pool", bound=1.5, enabled=True
    ):
        super().__init__()
        self.levels = tuple(levels)
        self.matrix = tuple(tuple(row) for row in matrix)
        self.keys = self.levels + (() if offset is None else (offset,))
        self.context, self.bound, self.enabled = context, bound, enabled
        self.inputs = len(self.matrix[0]) if self.matrix else 0
        names = self.keys + tuple(k for row in self.matrix for k in row)
        if (
            not self.inputs
            or not self.levels
            or len(self.keys) != len(self.matrix)
            or any(len(row) != self.inputs for row in self.matrix)
            or any(not isinstance(n, str) or not n for n in (*names, context))
            or len(set(names)) != len(names)
            or not math.isfinite(bound)
            or bound <= 0
            or type(enabled) is not bool
        ):
            raise ValueError("Supply distinct coefficients and a rectangular matrix")

    def initial(self, layout):
        return {
            "prior_readings": layout.zeros(len(self.levels)),
            "prior_context": layout.zeros(self.inputs),
            "has_reading": layout.zeros(dtype=torch.bool),
        }

    def forward(self, levels, exported, genes, memory):
        past = memory["prior_readings"]
        context = memory[self.context]
        older = memory["prior_context"]
        if (
            levels.shape != past.shape
            or context.shape != older.shape
            or levels.shape[-1] != len(self.levels)
            or context.shape[-1] != self.inputs
            or levels.shape[:-1] != context.shape[:-1]
        ):
            raise ValueError("Match the previous and current readings for each body")
        fixed = torch.stack([genes[k] for k in self.keys], -1)
        matrix = torch.stack([genes[k] for row in self.matrix for k in row], -1)
        if (
            fixed.shape[:-1] != levels.shape[:-1]
            or matrix.shape[:-1] != levels.shape[:-1]
        ):
            raise ValueError("Use one scalar at each locus for each individual")
        weights = fixed
        if self.enabled:
            slope = matrix.unflatten(-1, (len(self.keys), self.inputs))
            weights = weights + (slope * (context - older).unsqueeze(-2)).sum(-1)
        weights = weights.clamp(-self.bound, self.bound)
        fixed = fixed.clamp(-self.bound, self.bound)
        has_offset = len(self.keys) > len(self.levels)
        if has_offset and (exported is None or exported.shape != levels.shape):
            raise ValueError("Supply one outflow reading per level")

        def value(coef):
            scale = coef[..., : len(self.levels)]
            previous = (past * scale).sum(-1)
            current = (levels * scale).sum(-1)
            offset = exported.sum(-1) * coef[..., -1] if has_offset else None
            change = (current if offset is None else current + offset) - previous
            return previous, current, offset, change

        previous, current, offset, change = value(weights)
        valid = memory["has_reading"]
        return TransitionValue(
            previous,
            current,
            offset,
            {
                "prior_readings": levels,
                "prior_context": context,
                "has_reading": torch.ones_like(valid),
            },
            {
                "valuation": weights,
                "change": torch.where(valid, change, 0.0),
                "fixed_change": torch.where(valid, value(fixed)[-1], 0.0),
            },
        )
