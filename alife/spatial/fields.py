"""Continuous local fields with shared resources and conservative transfers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import torch
from torch import Tensor

from .geometry import Box, _constant


@dataclass(frozen=True)
class Grid:
    """Cell-centered fields using [world, x, y, ..., channel] axis order."""

    box: Box
    shape: tuple[int, ...]
    ordered_deposits: bool = False

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        if len(self.shape) != self.box.dim or any(n < 1 for n in self.shape):
            raise ValueError("Each spatial axis needs at least one cell")

    def _addresses(self, points: Tensor, linear: bool) -> tuple[Tensor, Tensor]:
        b = points.shape[0]
        scale = tuple(
            cells / size
            for cells, size in zip(self.shape, self.box.lengths, strict=True)
        )
        flat_stride = tuple(math.prod(self.shape[i + 1 :]) for i in range(self.box.dim))
        scaled = points.reshape(b, -1, self.box.dim) * _constant(
            scale, points.device, points.dtype
        )
        shape = _constant(self.shape, points.device, torch.long)
        strides = _constant(flat_stride, points.device, torch.long)
        if linear:
            scaled = scaled - 0.5
            base = scaled.floor()
            fraction = (scaled - base).unsqueeze(-2)
            neighbors = _constant(
                tuple(product([0, 1], repeat=self.box.dim)), points.device, torch.long
            )
            coords = base.long().unsqueeze(-2) + neighbors
            weights = torch.where(neighbors.bool(), fraction, 1 - fraction).prod(-1)
        else:
            coords = scaled.floor().long().unsqueeze(-2)
            weights = points.new_ones(coords.shape[:-1])
        if self.box.periodic:
            coords = coords.remainder(shape)
        else:
            coords = torch.minimum(coords.clamp_min(0), shape - 1)
        return (coords * strides).sum(-1), weights

    def cell_index(self, points: Tensor) -> Tensor:
        """Linear index of each containing cell in a batch of locations."""
        addresses, _ = self._addresses(points, linear=False)
        return addresses.reshape(*points.shape[:-1])

    def _flat(self, field):
        if field.shape[1:-1] != self.shape:
            raise ValueError(
                f"Expected spatial dimensions {self.shape}, received {field.shape[1:-1]}"
            )
        return field.reshape(field.shape[0], -1, field.shape[-1])

    @staticmethod
    def _take(flat, addresses):
        features = flat.shape[-1]
        ids = addresses.flatten(1)[..., None].expand(-1, -1, features)
        return flat.gather(1, ids).reshape(*addresses.shape, features)

    def sample(self, field: Tensor, points: Tensor, *, linear=True) -> Tensor:
        """Sample any layout of points [world, ..., dimension] at once."""
        addresses, weights = self._addresses(points, linear)
        values = self._take(self._flat(field), addresses)
        combined = (
            (values * weights[..., None]).sum(-2) if linear else values.squeeze(-2)
        )
        return combined.reshape(*points.shape[:-1], field.shape[-1])

    def deposit(
        self, field: Tensor, points: Tensor, amount: Tensor, *, linear=True
    ) -> Tensor:
        """Add a local source or sink, using the adjoint of sample.

        With ordered_deposits, each scatter has unique cell addresses per
        world. This avoids unordered additions on CUDA for strict replays.
        The extra launches scale with the number of sources.
        """
        addresses, weights = self._addresses(points, linear)
        features = field.shape[-1]
        flat = self._flat(field)
        if amount.shape != (*points.shape[:-1], features):
            raise ValueError("Deposit needs one amount vector per point")
        values = amount.reshape(*weights.shape[:2], 1, features) * weights[..., None]
        ids = addresses.flatten(1)[..., None].expand(-1, -1, features)
        payload = values.flatten(1, 2)
        if not self.ordered_deposits:
            return flat.scatter_add(1, ids, payload).view_as(field)
        # Interior corners are distinct on periodic grids at least two cells
        # wide. Clamping or wrapping a one-cell axis can merge corners.
        distinct = self.box.periodic and min(self.shape) > 1
        batch = addresses.shape[-1] if distinct else 1
        for target, addition in zip(
            ids.split(batch, 1), payload.split(batch, 1), strict=True
        ):
            flat = flat.scatter_add(1, target, addition)
        return flat.view_as(field)

    def share(
        self, stock: Tensor, points: Tensor, demand: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Simultaneous local withdrawal from the containing cell.

        Each cell serves competing nonnegative requests proportionally.
        All competitors across all populations must be in the same call.
        Returns remaining stock and receipts per consumer.
        """
        total = self.deposit(torch.zeros_like(stock), points, demand, linear=False)
        factor = torch.where(
            total > 0, stock / total.clamp_min(torch.finfo(stock.dtype).tiny), 0.0
        ).clamp(0, 1)
        received = demand * self.sample(factor, points, linear=False)
        return (stock - total).clamp_min(0), received

    def diffuse(self, field: Tensor, rate: float, decay: float = 0.0) -> Tensor:
        """Nearest-neighbor exchange with periodic or closed boundaries.

        Rate is the fraction exchanged with *each* axial neighbor per step.
        The decay term is a fraction of field lost in the same step.
        """
        if min(rate, decay) < 0 or 2 * self.box.dim * rate + decay > 1:
            raise ValueError("The explicit diffusion step must be nonnegative")
        result = (1 - 2 * self.box.dim * rate - decay) * field
        for axis, n in enumerate(self.shape, 1):
            for k in (-1, 1):
                if self.box.periodic:
                    neighbor = field.roll(k, axis)
                else:
                    indices = (torch.arange(n, device=field.device) + k).clamp(0, n - 1)
                    neighbor = field.index_select(axis, indices)
                result = result + rate * neighbor
        return result
