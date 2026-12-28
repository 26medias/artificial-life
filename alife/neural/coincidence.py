"""Learn reusable memory addresses from concurrent sensory streams."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Address:
    frames: int = 4
    hidden: int = 48
    local: int = 16
    keys: int = 12

    def __post_init__(self):
        if min(self.frames, self.hidden, self.local, self.keys) < 1:
            raise ValueError("Supply positive sensory dimensions")


class ArrayEncoder(nn.Module):
    """Compress each site's history, reconstruct it and pool a scene key.

    The same network applies at every receptor. Attention selects among
    measurements after the body samples the array. The key has no angular
    reference and can be used after a turn or change of receptor count.
    """

    def __init__(self, channels: int, spec: Address):
        super().__init__()
        if channels < 1:
            raise ValueError("Receptors must have at least one output")
        self.channels, self.spec = channels, spec
        n, h = spec.frames * channels, spec.hidden
        self.encoder = nn.Sequential(
            nn.Linear(n, h), nn.SiLU(), nn.Linear(h, spec.local)
        )
        self.decoder = nn.Sequential(
            nn.Linear(spec.local, h), nn.SiLU(), nn.Linear(h, n)
        )
        self.attention = nn.Linear(spec.local, 1, bias=False)
        self.project = nn.Sequential(
            nn.Linear(spec.local, h), nn.SiLU(), nn.Linear(h, spec.keys)
        )

    def encode(self, x):
        if (
            x.ndim < 3
            or x.shape[-3] != self.spec.frames
            or x.shape[-1] != self.channels
            or not x.shape[-2]
        ):
            raise ValueError("Expected sensory frames, sites and channels")
        return self.encoder(x.transpose(-3, -2).flatten(-2))

    def decode(self, local):
        y = self.decoder(local)
        return y.unflatten(-1, (self.spec.frames, self.channels)).transpose(-3, -2)

    def pool(self, local):
        weights = self.attention(local).softmax(-2)
        summary = (local * weights).sum(-2)
        return F.normalize(self.project(summary), dim=-1, eps=1e-6), weights.squeeze(-1)

    def forward(self, x):
        return self.pool(self.encode(x))[0]


class Concurrent(nn.ModuleDict):
    """Separate encoders with a common key width and no shared input channels."""

    def __init__(self, channels: dict[str, int], spec: Address = Address()):
        if len(channels) < 2:
            raise ValueError("Use at least two distinct senses")
        super().__init__(
            {name: ArrayEncoder(width, spec) for name, width in channels.items()}
        )
        self.spec = spec

    def forward(self, observations):
        if not observations or set(observations) - self.keys():
            raise ValueError("Supply readings from one or more configured senses")
        return {k: self[k](x) for k, x in observations.items()}


def coincidence(a, b, temperature: float = 0.1):
    """Symmetric matching loss. Each row names the same instant in both arrays."""
    if (
        a.shape != b.shape
        or a.ndim != 2
        or len(a) < 2
        or not 0 < temperature < float("inf")
    ):
        raise ValueError("Use two matching matrices and a positive temperature")
    score = (a @ b.T) / temperature
    target = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(score, target) + F.cross_entropy(score.T, target))
