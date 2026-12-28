"""Estimate the expected improvement of a measurement from pre-action activity."""

import math

import torch
from torch import nn


class ViewValue(nn.Module):
    """A shared value estimator for candidate postures, independent of ray count.

    For each requested action, posture is expressed in the local coordinates
    of every ray. Aggregate evidence using both the entire field and the
    predicted contact distribution. The current forecast includes silence.
    """

    def __init__(self, latent, horizon, *, hidden=24):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(latent + horizon + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden * 2 + 1, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )

    def forward(self, latent, contact, posture):
        """Single candidate posture per item, with leading axes like the latent image."""
        if latent.shape[:-1] != contact.shape[:-1] or posture.shape != (
            *latent.shape[:-1],
            2,
        ):
            raise ValueError(
                "Each ray needs latent activity, forecast and proposed posture"
            )
        local = self.local(torch.cat((latent, contact, posture), -1))
        bearing = contact.logsumexp(-1)
        odds = bearing.logsumexp(-1) - math.log(contact.shape[-1] * contact.shape[-2])
        expected = (local * bearing.softmax(-1).unsqueeze(-1)).sum(-2)
        combined = torch.cat(
            (expected, local.mean(-2), odds.sigmoid().unsqueeze(-1)), -1
        )
        return self.value(combined).squeeze(-1)

    @staticmethod
    def choose(values, price):
        """Return 0 for no additional measurement. Resolve ties in favor of rest."""
        if not math.isfinite(price) or price < 0 or not values.shape[-1]:
            raise ValueError(
                "Specify a finite nonnegative price and at least one movement"
            )
        return torch.cat(
            (torch.zeros_like(values[..., :1]), values - price), -1
        ).argmax(-1)
