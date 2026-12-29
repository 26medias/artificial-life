"""Learn what to store about a local sensation when the next one arrives."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from alife.neural.encoding import PointCodec


@dataclass(frozen=True)
class TraceSpec:
    channels: int = 6
    code: int = 8
    keys: int = 12
    values: int = 4
    hidden: int = 32
    retention: float = 0.97

    def __post_init__(self):
        if (
            not all(
                type(v) is int and v >= 1
                for v in (self.channels, self.code, self.keys, self.values, self.hidden)
            )
            or not 0 <= self.retention <= 1
        ):
            raise ValueError("Use positive widths and a retention fraction")


class CircularMean(nn.Module):
    """Average codes across neighboring receptors on a closed ring."""

    def __init__(self, radius):
        super().__init__()
        if type(radius) is not int or radius < 0:
            raise ValueError("Expected a nonnegative number of neighbors per side")
        self.radius = radius

    def forward(self, code):
        width = 2 * self.radius + 1
        if code.ndim < 2 or code.shape[-2] < width:
            raise ValueError("Use a ring at least as wide as the receptive field")
        if not self.radius:
            return code
        total = code
        for i in range(1, self.radius + 1):
            total = total + (code.roll(i, -2) + code.roll(-i, -2))
        return total / width


class TransitionField(nn.Module):
    """A matrix shared across a body's receptors, written using the preceding keys.

    Each receptor proposes a write after seeing a change. Readout at the
    current keys precedes the write. No world identities enter the matrix.
    """

    def __init__(self, spec=TraceSpec(), *, context=None):
        super().__init__()
        self.spec = spec
        self.context = nn.Identity() if context is None else context
        self.codec = PointCodec(spec.channels, spec.code, spec.hidden)
        self.address = nn.Linear(spec.code, spec.keys)
        self.writer = nn.Sequential(
            nn.Linear(2 * spec.code, spec.hidden),
            nn.Tanh(),
            nn.Linear(spec.hidden, spec.values + 1),
        )

    def initial(self, layout, receptors):
        if type(receptors) is not int or receptors < 1:
            raise ValueError("Use at least one receptor")
        return {
            "previous": layout.zeros(receptors, self.spec.code),
            "ready": layout.zeros(dtype=torch.bool),
            "links": layout.zeros(self.spec.keys, self.spec.values),
        }

    def keys(self, code):
        return F.normalize(self.address(code), dim=-1, eps=1e-6)

    def forward(self, readings, memory):
        old = memory["previous"]
        matrix = memory["links"]
        cfg = self.spec
        if (
            readings.ndim != 4
            or readings.shape[-1] != cfg.channels
            or not readings.shape[-2]
            or old.shape != (*readings.shape[:-1], cfg.code)
            or matrix.shape != (*readings.shape[:2], cfg.keys, cfg.values)
        ):
            raise ValueError("Use consecutive frames on the same receptor array")
        code = self.codec.encode(readings)
        error = (self.codec.decode(code) - readings).square().mean((-2, -1))
        recall = self.keys(code) @ matrix
        keys = self.keys(old)
        proposals = self.writer(torch.cat((old, self.context(code)), -1))
        # One silent alternative competes with all bearings for write strength.
        weights = F.pad(proposals[..., -1], (0, 1)).softmax(-1)[..., :-1]
        weights = weights * memory["ready"].unsqueeze(-1)
        retained = cfg.retention * matrix
        residual = proposals[..., :-1].tanh() - keys @ retained
        new = retained + keys.transpose(-1, -2) @ (residual * weights.unsqueeze(-1))
        return (
            code,
            recall,
            {"previous": code, "links": new, "ready": torch.ones_like(memory["ready"])},
            {"writes": weights, "reconstruction": error},
        )
