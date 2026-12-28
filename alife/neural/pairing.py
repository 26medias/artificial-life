"""A private prediction from one sensory vector to another."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from alife.core import Layout
from alife.neural.memory import delta_update


class Pairing(nn.Module):
    """Learn from coincident readings. The two inputs can have different widths.

    The weights are explicit private state. This module has no parameters
    shared across lives. Reading a prediction never changes the association.
    """

    def __init__(self, source: int, target: int, *, rate: float = 0.1):
        super().__init__()
        if min(source, target) < 1 or not 0 <= rate <= 1:
            raise ValueError("Supply two positive widths and a rate in [0, 1]")
        self.source, self.target, self.rate = source, target, rate

    def initial(self, layout: Layout):
        return layout.zeros(self.source, self.target)

    def observe(self, weights, source, target, valid=None):
        """Associate simultaneous nonblank vectors at each active slot."""
        if weights.shape[-2:] != (self.source, self.target):
            raise ValueError("Unexpected private projection size")
        usable = source.ne(0).any(-1) & target.ne(0).any(-1)
        if valid is not None:
            if valid.shape != usable.shape or valid.dtype != torch.bool:
                raise ValueError("Use one boolean per pair")
            usable = usable & valid
        return delta_update(
            weights,
            F.normalize(source, dim=-1, eps=1e-6),
            F.normalize(target, dim=-1, eps=1e-6),
            usable.to(weights.dtype) * self.rate,
        )

    def forward(self, weights, source):
        if (
            weights.shape[-2:] != (self.source, self.target)
            or weights.shape[:-1] != source.shape
        ):
            raise ValueError("Use the current sensory vector for each private map")
        prediction = (source.unsqueeze(-2) @ weights).squeeze(-2)
        return F.normalize(prediction, dim=-1, eps=1e-6)
