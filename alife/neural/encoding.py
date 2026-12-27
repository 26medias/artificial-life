"""Trainable sensory compression with arbitrary leading axes."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class PointCodec(nn.Sequential):
    """Tied pointwise encoder, nonlinear decoder. Locations are kept separate."""

    def __init__(self, channels: int, latent: int, hidden: int):
        super().__init__(
            nn.Linear(channels, latent),
            nn.Tanh(),
            nn.Linear(latent, hidden),
            nn.Tanh(),
            nn.Linear(hidden, channels),
        )

    def encode(self, x: Tensor) -> Tensor:
        return self[0](x).tanh()

    def decode(self, z: Tensor) -> Tensor:
        return self[4](self[2](z).tanh())


def moments(z: Tensor, directions: Tensor, proximity: Tensor | None = None) -> Tensor:
    """Signed first moments in the receptor frame, optionally with a near term."""
    if proximity is not None:
        z = torch.cat((z, z * proximity.unsqueeze(-1)), -1)
    return (z.transpose(-1, -2) @ directions) / directions.shape[0]


class AttentionPool(nn.Module):
    """Attend to an arbitrary number of locations after local encoding."""

    def __init__(self, features: int, context: int, width: int):
        super().__init__()
        self.query = nn.Linear(context, width)
        self.keys = nn.Linear(features, width, bias=False)
        self.value = nn.Linear(features, width)
        self.scale = width**-0.5

    def forward(
        self, local: Tensor, context: Tensor, *, present: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        query = self.query(context).unsqueeze(-2)
        score = (query * self.keys(local)).sum(-1) * self.scale
        if present is None:
            weight = score.softmax(-1)
        else:
            # A blank image yields an empty summary, including the value bias.
            masked = score.masked_fill(~present, torch.finfo(score.dtype).min)
            weight = masked.softmax(-1) * present
        return (self.value(local) * weight[..., None]).sum(-2), weight
