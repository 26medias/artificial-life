"""Small derivative-free population search with explicit sampling and selection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from alife.core import RandomStream


@dataclass(frozen=True)
class Distribution:
    """Independent quantitative parameters for cross-entropy search."""

    center: Tensor
    scale: Tensor

    @classmethod
    def start(cls, dimensions, spread, device="cpu"):
        if dimensions < 1 or spread <= 0:
            raise ValueError("The distribution must have a positive width")
        return cls(
            torch.zeros(dimensions, device=device),
            torch.full((dimensions,), float(spread), device=device),
        )

    def sample(self, n: int, rng: RandomStream):
        return self.center + self.scale * rng.normal(
            n, self.center.shape[0], dtype=self.center.dtype
        )

    def select(
        self, candidates: Tensor, fitness: Tensor, elite: int, *, rate=0.35, floor=0.075
    ):
        if (
            candidates.ndim != 2
            or fitness.shape != candidates.shape[:1]
            or candidates.shape[1:] != self.center.shape
        ):
            raise ValueError(
                "Supply a matrix of candidate parameters and a score per row"
            )
        if not 2 <= elite < len(candidates) or not 0 < rate <= 1 or floor <= 0:
            raise ValueError("Invalid selection parameters")
        top = candidates.index_select(0, fitness.topk(elite).indices)
        return Distribution(
            self.center.lerp(top.mean(0), rate),
            self.scale.lerp(top.std(0), rate).clamp_min(floor),
        )
