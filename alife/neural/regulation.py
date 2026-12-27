"""Neural control and explicit dynamics for private, bounded internal signals."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from alife.core import Layout, select


def accumulate(pool, drive, retention, uptake, inhibition):
    residual = pool * retention
    effective = drive.clamp(0, 1) / (1 + pool @ inhibition)
    return residual + (1 - residual) * uptake * effective


class Kinetics(nn.Module):
    """A leaky reservoir with saturating input and cross-inhibition.

    A drive of zero multiplies the old pool by its retention factor.
    Interactions inhibit new secretion and cannot produce material on their own.
    No gradients are needed to run this mechanism.
    """

    def __init__(
        self, retention: Tensor, uptake: Tensor, inhibition: Tensor | None = None
    ):
        super().__init__()
        if retention.ndim != 1 or not len(retention) or uptake.shape != retention.shape:
            raise ValueError("Supply one retention and one uptake per signal")
        for x in [retention, uptake]:
            if not x.is_floating_point() or not ((x >= 0) & (x <= 1)).all():
                raise ValueError("Kinetic coefficients must lie in [0,1]")
        if inhibition is None:
            inhibition = retention.new_zeros(len(retention), len(retention))
        if (
            inhibition.shape != (len(retention), len(retention))
            or not (inhibition >= 0).all()
            or not inhibition.isfinite().all()
        ):
            raise ValueError("Inhibition must be a finite, nonnegative square matrix")
        self.register_buffer("retention", retention.detach().clone())
        self.register_buffer("uptake", uptake.detach().clone().to(retention))
        self.register_buffer("inhibition", inhibition.detach().clone().to(retention))

    def forward(self, pool: Tensor, drive: Tensor) -> Tensor:
        return accumulate(pool, drive, self.retention, self.uptake, self.inhibition)


class FittedKinetics(nn.Module):
    """Learn bounded rates across lives while retaining the physical update law."""

    def __init__(self, initial: Kinetics):
        super().__init__()
        for name in ("retention", "uptake"):
            x = getattr(initial, name)
            if ((x <= 0) | (x >= 1)).any():
                raise ValueError("Initial rates must lie strictly inside (0,1)")
        self.keep = nn.Parameter(initial.retention.logit())
        self.fill = nn.Parameter(initial.uptake.logit())
        self.register_buffer("inhibition", initial.inhibition.detach().clone())

    @property
    def retention(self):
        return self.keep.sigmoid()

    @property
    def uptake(self):
        return self.fill.sigmoid()

    def forward(self, pool: Tensor, drive: Tensor) -> Tensor:
        return accumulate(pool, drive, self.retention, self.uptake, self.inhibition)


class Regulator(nn.Module):
    """Frame history feeds a small network on an organism-local clock.

    Drive is held between updates. Concentrations advance on every tick.
    Each organism's clock is part of its private state and resets at birth.
    """

    def __init__(
        self,
        features: int,
        hidden: int,
        kinetics: Kinetics | FittedKinetics,
        *,
        frames: int = 3,
        period: int = 2,
    ):
        super().__init__()
        if min(features, hidden, period, frames) < 1:
            raise ValueError("All regulator dimensions must be positive")
        self.period = period
        self.features = features
        self.frames = frames
        self.kinetics = kinetics
        self.channels = len(kinetics.retention)
        self.network = nn.Sequential(
            nn.Linear(features * frames + self.channels, hidden),
            nn.Tanh(),
            nn.Linear(hidden, self.channels),
            nn.Sigmoid(),
        )

    def initial(self, layout: Layout) -> dict[str, Tensor]:
        return {
            "history": layout.zeros(self.frames, self.features),
            "phase": layout.zeros(dtype=torch.long),
            "drive": layout.zeros(self.channels),
            "pool": layout.zeros(self.channels),
        }

    def forward(self, frame: Tensor, state: dict[str, Tensor]) -> dict[str, Tensor]:
        history = torch.cat((state["history"][..., 1:, :], frame.unsqueeze(-2)), -2)
        candidate = self.network(torch.cat((history.flatten(-2), state["pool"]), -1))
        drive = select(state["phase"] == 0, candidate, state["drive"])
        return {
            "history": history,
            "phase": (state["phase"] + 1).remainder(self.period),
            "drive": drive,
            "pool": self.kinetics(state["pool"], drive),
        }


def reservoirs(channels: int) -> Kinetics:
    """Reference setting. The first two pools mutually inhibit secretion."""
    if channels < 2:
        raise ValueError("The reference kinetics need at least two pools")
    inhibition = torch.zeros(channels, channels)
    inhibition[0, 1] = inhibition[1, 0] = 0.45
    return Kinetics(
        torch.linspace(0.58, 0.96, channels),
        torch.linspace(0.63, 0.19, channels),
        inhibition,
    )
