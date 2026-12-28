"""Forecast future touch from a short unsegmented sequence of panoramic images."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Outlook:
    channels: int = 6
    frames: int = 4
    horizon: int = 5
    hidden: int = 32
    latent: int = 16
    intensity: bool = False

    def __post_init__(self):
        if (
            min(self.channels, self.horizon, self.hidden, self.latent) < 1
            or self.frames < 2
        ):
            raise ValueError("Supply positive dimensions and at least two images")


class TemporalRing(nn.Module):
    """Each bearing shares weights and has the same circular neighborhood.

    Images have arbitrary leading axes followed by time, bearing and channel.
    Angles wrap at the seam. A tick without a hit generates no skin signal.
    """

    def __init__(self, spec: Outlook, *, touch_channels: int | None = None):
        super().__init__()
        self.spec = spec
        if touch_channels is None:
            touch_channels = spec.channels
        if type(touch_channels) is not int or touch_channels < 1:
            raise ValueError("The tactile target needs at least one channel")
        features = spec.channels * spec.frames
        h = spec.hidden
        k = spec.latent

        def window(source, target, size, dilation=1):
            return nn.Conv1d(
                source,
                target,
                size,
                padding=dilation * (size // 2),
                dilation=dilation,
                padding_mode="circular",
            )

        self.encoder = nn.Sequential(
            window(features + spec.frames * int(spec.intensity), h, 5),
            nn.SiLU(),
            window(h, h, 5),
            nn.SiLU(),
            window(h, h, 5, 2),
            nn.SiLU(),
            window(h, k, 5, 3),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(nn.Linear(k, h), nn.SiLU(), nn.Linear(h, features))
        self.contact = nn.Linear(k, spec.horizon)
        self.skin = nn.Linear(k, touch_channels)

    def encode(self, images):
        f, r, c = images.shape[-3:]
        if f != self.spec.frames or c != self.spec.channels or r < 6:
            raise ValueError("Expected an ordered sequence of complete circular images")
        x = images.transpose(-2, -1).reshape(-1, f * c, r)
        if self.spec.intensity:
            # Intensity is derived from the measured bands in each pixel.
            light = images.norm(dim=-1).reshape(-1, f, r)
            x = torch.cat((x, light), dim=-2)
        z = self.encoder(x).transpose(1, 2)
        return z.reshape(*images.shape[:-3], r, self.spec.latent)

    def decode(self, latent):
        return (
            self.decoder(latent)
            .unflatten(-1, (self.spec.frames, self.spec.channels))
            .transpose(-2, -3)
        )

    def forecast(self, z):
        # A single null outcome plus a distribution over future skin ports and ticks.
        rays = z.shape[-2]
        scores = self.contact(z).transpose(-1, -2) - math.log(rays * self.spec.horizon)
        flat = scores.flatten(-2)
        logits = torch.cat((torch.zeros_like(flat[..., :1]), flat), -1)
        weight = flat.softmax(-1).unflatten(-1, (self.spec.horizon, rays)).sum(-2)
        signature = (self.skin(z) * weight.unsqueeze(-1)).sum(-2)
        return logits, signature

    def forward(self, images):
        z = self.encode(images)
        logits, signature = self.forecast(z)
        return logits, signature, self.decode(z)
