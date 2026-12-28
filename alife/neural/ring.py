"""Local receptive fields for a circular set of senses and motor commands."""

from __future__ import annotations

import torch
from torch import nn


class RingActions(nn.Module):
    """Expand the full sensory array into a feature vector per possible heading.

    The ordered ring is an architectural bias. Each relative angular offset in
    each sensory channel has a separate coefficient. The signs and preferred
    offsets are unconstrained. Untied mode gives every command its own weights
    in the original coordinate system instead of tying weights across rotations.
    A final coefficient controls rest, the first command, in both modes.
    """

    def __init__(self, count, channels=1, *, tied=True, rest=0.35):
        super().__init__()
        if min(count, channels) < 1:
            raise ValueError("An empty ring cannot support motor choices")
        self.count, self.channels = count, channels
        self.tied, self.rest = tied, rest
        self.width = count * channels * (1 if tied else count) + 1
        k = torch.arange(count)
        self.register_buffer("turn", (k[None, :] + k[:, None]) % count)
        self.register_buffer("identity", torch.eye(count))

    def forward(self, ring):
        if ring.ndim != 4 or ring.shape[-2:] != (self.count, self.channels):
            raise ValueError("Expect a complete ring per world and slot")
        if self.tied:
            movement = ring[:, :, self.turn, :].flatten(-2)
        else:
            movement = (
                self.identity[..., None] * ring.flatten(-2)[:, :, None, None, :]
            ).flatten(-2)
        extra = torch.zeros_like(movement[..., :1])
        movement = torch.cat([movement, extra], -1)
        still = torch.zeros_like(movement[..., :1, :])
        still[..., -1] = self.rest
        return torch.cat([still, movement], -2)
