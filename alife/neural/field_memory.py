"""A private associative memory updated from every site in a sensory field."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from alife.neural.encoding import PointCodec


@dataclass(frozen=True)
class FieldSpec:
    channels: int
    keys: int = 12
    values: int = 4
    hidden: int = 20
    retention: float = 0.96

    def __post_init__(self):
        if (
            min(self.channels, self.keys, self.values, self.hidden) < 1
            or not 0 <= self.retention <= 1
        ):
            raise ValueError("Use positive widths and retention between zero and one")


class FieldMemory(nn.Module):
    """Read before writing, with one shared matrix per individual.

    Measurements have shape [world, slot, site, channel]. The number and
    order of sites need not persist. No action index or consequence is
    required. A soft allocation of writes plus one no-write option bounds
    the total weight of the simultaneous updates by one.
    """

    def __init__(self, spec: FieldSpec):
        super().__init__()
        self.spec = spec
        self.codec = PointCodec(spec.channels, spec.keys, spec.hidden)
        self.address = nn.Linear(spec.keys, spec.keys)
        self.write = nn.Sequential(
            nn.Linear(spec.keys + spec.values, spec.hidden),
            nn.Tanh(),
            nn.Linear(spec.hidden, spec.values + 1),
        )

    def initial(self, layout):
        return layout.zeros(self.spec.keys, self.spec.values)

    def forward(self, samples, matrix, *, present=None):
        cfg = self.spec
        if (
            samples.ndim != 4
            or samples.shape[-2] < 1
            or samples.shape[-1] != cfg.channels
            or matrix.shape != (*samples.shape[:2], cfg.keys, cfg.values)
        ):
            raise ValueError(
                "Expected a local sensory field and a private matrix per body"
            )
        if present is not None:
            if present.shape != samples.shape[:-1] or present.dtype != torch.bool:
                raise ValueError("Supply a boolean mask per site")
            samples = samples.masked_fill(~present.unsqueeze(-1), 0)
        code = self.codec.encode(samples)
        keys = F.normalize(self.address(code), dim=-1, eps=1e-6)
        recalled = keys @ matrix
        commands = self.write(torch.cat((code, recalled), -1))
        logits = commands[..., -1]
        error = (self.codec.decode(code) - samples).square().mean(-1)
        if present is not None:
            logits = logits.masked_fill(~present, torch.finfo(logits.dtype).min)
            recalled = recalled * present.unsqueeze(-1)
            error = (error * present).sum(-1) / present.sum(-1).clamp_min(1)
        else:
            error = error.mean(-1)
        weights = F.pad(logits, (0, 1)).softmax(-1)[..., :-1]
        target = commands[..., :-1].tanh()
        delta = weights.unsqueeze(-1) * (target - cfg.retention * recalled)
        updated = cfg.retention * matrix + keys.transpose(-1, -2) @ delta
        return recalled, updated, {"field_write": weights, "field_error": error}
