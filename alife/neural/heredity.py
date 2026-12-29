"""A small neural circuit whose weights can differ for every living body."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from alife.core import Genome, Trait


@dataclass(frozen=True)
class CircuitSpec:
    inputs: int
    hidden: int
    outputs: int
    retention: float = 0.70

    def __post_init__(self):
        if (
            min(self.inputs, self.hidden, self.outputs) < 1
            or not 0 <= self.retention < 1
        ):
            raise ValueError("Invalid inherited circuit")

    @property
    def shapes(self):
        return {
            "afferent": (self.hidden, self.inputs + self.hidden + 1),
            "efferent": (self.outputs, self.hidden + 1),
        }

    @property
    def loci(self):
        return sum(a * b for a, b in self.shapes.values())

    def genome(self, *, scale=0.55, mutation=0.18, changes=1.0, bound=4.0):
        return Genome(
            **{
                k: Trait(
                    0.0,
                    spread=scale,
                    mutation=mutation,
                    probability=changes / self.loci,
                    low=-bound,
                    high=bound,
                    shape=shape,
                )
                for k, shape in self.shapes.items()
            }
        )


def affine(signals, synapses):
    """Apply an independent affine map for each item of a batch."""
    inputs = signals.shape[-1]
    if signals.shape[:-1] != synapses.shape[:-2] or inputs + 1 != synapses.shape[-1]:
        raise ValueError("Incompatible features and inherited synapses")
    x = torch.cat([signals, torch.ones_like(signals[..., :1])], -1)
    return (synapses @ x.unsqueeze(-1)).squeeze(-1)


def project_sites(readings, synapses):
    """Apply one inherited linear map to all receptor sites on each body.

    Readings have shape [world, slot, site, input]. Weights have shape
    [world, slot, output, input]. There is no intercept, so a silent
    receptor makes no contribution. Never broadcast another body's map.
    """
    if (
        readings.ndim != 4
        or synapses.ndim != 4
        or readings.shape[:2] != synapses.shape[:2]
        or readings.shape[-1] != synapses.shape[-1]
        or not all((*readings.shape, synapses.shape[-2]))
    ):
        raise ValueError("Supply one local map for every array of readings")
    return readings @ synapses.transpose(-1, -2)


class InheritedCell(nn.Module):
    """Leaky recurrent units, with no shared synapses or transmitted activity."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec

    def initial(self, layout):
        return {"activity": layout.zeros(self.spec.hidden)}

    def forward(self, x, state, genes):
        old = state["activity"]
        inputs = torch.cat([x, old], -1)
        candidate = affine(inputs, genes["afferent"]).tanh()
        active = old.lerp(candidate, 1 - self.spec.retention)
        return affine(active, genes["efferent"]), {"activity": active}
