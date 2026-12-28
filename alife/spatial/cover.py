"""Simultaneous extraction from a surface with renewable stock and cover."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .fields import Grid


@dataclass(frozen=True)
class Cover:
    """Two local fractions, the remaining stock and its accessibility.

    Wear is additive per unit of work. Closure and refill are fractions of
    the gap to the resting state per tick. An initially bare surface stays
    bare if closure is zero. No movement vector enters this interaction.
    """

    wear: float = 0.09
    closure: float = 0.08
    refill: float = 0.004
    rate: float = 0.15
    initial: float = 0.0

    def __post_init__(self):
        if not all(
            0 <= x <= 1
            for x in (self.wear, self.closure, self.refill, self.rate, self.initial)
        ):
            raise ValueError("Surface fractions must lie between zero and one")

    def start(self, grid: Grid, worlds: int, *, device=None, dtype=torch.float32):
        if worlds < 1 or not dtype.is_floating_point:
            raise ValueError("Use positive world count and floating quantities")
        stock = torch.ones((worlds, *grid.shape), device=device, dtype=dtype)
        access = torch.full_like(stock, self.initial)
        return torch.stack((stock, access), -1)

    def replenish(self, stock: Tensor) -> Tensor:
        """Return the representable stock after renewal, before consumption."""
        return stock + (1 - stock) * self.refill

    def settle(self, surface: Tensor, pressure: Tensor, demand: Tensor):
        """Simultaneous local settlement for a nonnegative pressure and demand.

        Return the next surface and a multiplier for every unit of demand.
        Settlement first restores part of the missing stock and closes part
        of the opening. Current pressure then exposes stock before intake.
        """
        if surface.shape != (*demand.shape, 2) or demand.shape != pressure.shape:
            raise ValueError("Use one pressure and demand per surface cell")
        stock, exposed = surface.unbind(-1)
        supply = self.replenish(stock)
        access = ((1 - self.closure) * exposed + self.wear * pressure).clamp_max(1)
        available = access * self.rate
        unit = torch.minimum(
            available, supply / demand.clamp_min(torch.finfo(surface.dtype).tiny)
        )
        unit = torch.where(demand > 0, unit, 0.0)
        left = (supply - unit * demand).clamp_min(0.0)
        return torch.stack((left, access), -1), unit

    def contact(self, grid: Grid, surface: Tensor, points: Tensor, active: Tensor):
        """One unit of work and one unit of demand per active contact.

        The scatter sums small integers, preserving exact equality under
        simultaneous contacts on an accelerator. Use settle directly with a
        separate aggregation of pressure and demand for heterogeneous bodies.
        """
        if (
            points.ndim != 3
            or points.shape[:-1] != active.shape
            or active.dtype != torch.bool
            or points.shape[0] != surface.shape[0]
            or points.shape[-1] != grid.box.dim
            or surface.shape[1:] != (*grid.shape, 2)
        ):
            raise ValueError("Supply a compatible field and one position per contact")
        ids = grid.cell_index(points)
        totals = (
            torch.zeros_like(surface[..., 0])
            .flatten(1)
            .scatter_add(1, ids, active.to(surface.dtype))
            .view(surface.shape[:-1])
        )
        new, unit = self.settle(surface, totals, totals)
        return new, unit.flatten(1).gather(1, ids) * active
