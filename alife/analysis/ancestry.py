"""Trace ancestry and the first members to meet an observed criterion."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import gather


@dataclass(frozen=True)
class Descent:
    """A closed set of asexual populations with discrete replacement.

    Indices refer to slots in the previous generation. Founders have labels
    from zero up to population size minus one within their own population.
    The observation flag never enters the genome or the controller.
    """

    generation: int
    founders: torch.Tensor
    first: torch.Tensor
    marked: torch.Tensor

    @classmethod
    def start(cls, layout):
        founders = torch.arange(layout.slots, device=layout.device).expand(layout.shape)
        first = torch.full((layout.worlds,), -1, dtype=torch.long, device=layout.device)
        return cls(0, founders, first, layout.zeros(dtype=torch.bool))

    def advance(self, parents, event):
        if (
            parents.shape != self.founders.shape
            or parents.dtype != torch.long
            or event.shape != parents.shape
            or event.dtype != torch.bool
            or parents.device != self.founders.device
            or event.device != parents.device
        ):
            raise ValueError("One parent and observation flag per member required")
        start = (self.first < 0) & event.any(-1)
        current = torch.where(start[:, None], event, self.marked)
        first = torch.where(start, self.generation, self.first)
        return Descent(
            self.generation + 1,
            gather(self.founders, parents),
            first,
            gather(current, parents),
        )

    def census(self):
        """Count original lineages and descendants of first qualifying members."""
        sizes = torch.zeros_like(self.founders)
        sizes.scatter_add_(1, self.founders, torch.ones_like(self.founders))
        return {
            "first": self.first,
            "descendants": self.marked.sum(-1),
            "founders": (sizes > 0).sum(-1),
            "largest": sizes.amax(-1),
        }
