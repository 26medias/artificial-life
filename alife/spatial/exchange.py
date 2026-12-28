"""Simultaneous, resource-limited exchange across physical contacts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from alife.spatial.geometry import Box, entry_time


def contacts(
    box: Box, position: Tensor, velocity: Tensor, radius: Tensor, alive: Tensor
) -> Tensor:
    """Swept contact over the entire step, excluding empty slots and self.

    Bodies have permeable boundaries. Their paths are prescribed for this
    step. No clipping, bounce, sequential turn order or targeting is applied.
    For periodic geometry see the nearest-image bound in entry_time.
    """
    n = position.shape[1]
    t = entry_time(
        box,
        position.unsqueeze(1) - position.unsqueeze(2),
        velocity.unsqueeze(1) - velocity.unsqueeze(2),
        radius[:, None, :] + radius[:, :, None],
    )
    active = alive[:, None, :] & alive[:, :, None]
    return (
        active & t.isfinite() & ~torch.eye(n, dtype=torch.bool, device=position.device)
    )


@dataclass(frozen=True)
class Transfers:
    """Two directed flows. Row i pays column j in each matrix."""

    offered: Tensor
    extracted: Tensor

    def received(self):
        return (self.offered + self.extracted).sum(-2)

    def paid(self):
        return (self.offered + self.extracted).sum(-1)

    def tactile(self, feature: Tensor):
        """Flow-weighted mixture of the physical features of contact partners."""
        crossing = self.offered + self.extracted
        incidence = crossing + crossing.transpose(-1, -2)
        total = incidence.sum(-1, keepdim=True)
        return (incidence @ feature) / total.clamp_min(torch.finfo(feature.dtype).tiny)


def settle(
    touch: Tensor, available: Tensor, offer: Tensor, extract: Tensor
) -> Transfers:
    """Match all offers and withdrawal attempts against pre-interaction energy.

    Each body distributes its per-step efforts equally over *all* contacts.
    Outgoing flows compete proportionally at each source. A shortfall is
    never reassigned and incoming energy cannot be spent a second time.
    A caller can disable either motor or set a separate efficiency on receipt.
    """
    if (
        available.ndim != 2
        or offer.shape != available.shape
        or extract.shape != available.shape
        or touch.dtype != torch.bool
        or touch.shape != (*available.shape, available.shape[1])
    ):
        raise ValueError(
            "Expected one contact matrix and aligned body accounts per world"
        )
    share = touch.to(available.dtype)
    share = share / share.sum(-1, keepdim=True).clamp_min(1)
    given = offer.clamp_min(0).unsqueeze(-1) * share
    taken = (extract.clamp_min(0).unsqueeze(-1) * share).transpose(-1, -2)
    total = (given + taken).sum(-1, keepdim=True)
    available = available.clamp_min(0).unsqueeze(-1)
    # Cap the numerator before the division. This also keeps gradients finite
    # when a body has no demand or very little energy.
    denominator = torch.where(total > 0, total, torch.ones_like(total))
    fraction = torch.minimum(available, total) / denominator
    return Transfers(given * fraction, taken * fraction)
