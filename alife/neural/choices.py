"""Shared choice rules that can move between bodies with different motor banks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from alife.neural.heredity import CircuitSpec, InheritedCell
from alife.neural.regulation import Regulator, reservoirs
from alife.neural.sites import categorical


def initial(layout, options):
    if type(options) is not int or options < 2:
        raise ValueError("Use at least two choices")
    return {
        "actor": layout.zeros(options),
        "experienced": layout.zeros(dtype=torch.bool),
    }


def evidence(memory, payoff):
    """Only the individual's previous index and received payoff are available."""
    options = memory["actor"].shape[-1]
    used = memory["index"]
    prior = memory["experienced"]
    if used.shape != payoff.shape or prior.shape != payoff.shape:
        raise ValueError("Supply one previous selection and one payoff per body")
    selected = used[..., None] == torch.arange(options, device=used.device)
    last = torch.where(prior, payoff, 0.0)
    return (selected & prior[..., None]).to(payoff.dtype), last


class InheritedChoice(nn.Module):
    """Each individual shares one circuit across its own options, with private activity."""

    def __init__(self, *, hidden=4, retention=0.3, scale=3.0):
        super().__init__()
        if type(hidden) is not int or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Use an integer circuit size and positive scale")
        self.spec = CircuitSpec(2, hidden, 1, retention)
        self.gene_shapes = self.spec.shapes
        self.cell = InheritedCell(self.spec)
        self.scale = scale

    def initial(self, layout, options):
        return {
            **initial(layout, options),
            "activity": layout.zeros(options, self.spec.hidden),
        }

    def forward(self, memory, payoff, draw, genes):
        used, last = evidence(memory, payoff)
        if draw.shape != payoff.shape or genes.keys() != self.gene_shapes.keys():
            raise ValueError("Supply matching individual draws and synapses")
        frame = torch.stack((used, last[..., None].expand_as(used)), -1)
        if any(
            genes[k].shape != (*payoff.shape, *shape)
            for k, shape in self.gene_shapes.items()
        ):
            raise ValueError("Require a separate circuit per body")
        shared = {
            k: genes[k].unsqueeze(-3).expand(*used.shape, *shape)
            for k, shape in self.gene_shapes.items()
        }
        scores, state = self.cell(frame, memory, shared)
        logits = self.scale * scores.squeeze(-1)
        choice = categorical(logits.softmax(-1), draw)
        return (
            choice,
            {
                **state,
                "experienced": torch.ones_like(memory["experienced"]),
                "actor": logits,
            },
            {},
        )


@dataclass(frozen=True)
class Choice:
    read: Literal["pool", "direct"] = "pool"
    hidden: int = 20
    frames: int = 3
    channels: int = 4

    def __post_init__(self):
        if (
            self.read not in ("pool", "direct")
            or min(self.hidden, self.frames) < 1
            or self.channels < 2
        ):
            raise ValueError("Invalid memory or drive dimensions")


class ChoiceNetwork(nn.Module):
    """Learn how a previous outcome affects the next choice.

    Every option has its own concentrations and recent history. The same
    network acts at each option, taking a bit for use on the previous bout
    and a copy of the whole body's measured intake. Only the softmax compares
    the options. No parameters depend on the number or meaning of the choices.
    The value network is a training baseline with detached inputs.
    """

    def __init__(self, spec=Choice()):
        super().__init__()
        self.spec = spec
        self.regulator = Regulator(
            2, spec.hidden, reservoirs(spec.channels), frames=spec.frames, period=1
        )
        self.score = nn.Linear(spec.channels, 1, bias=False)
        nn.init.zeros_(self.score.weight)
        self.critic = nn.Sequential(
            nn.Linear(2 * spec.channels + 1, spec.hidden),
            nn.Tanh(),
            nn.Linear(spec.hidden, 1),
        )

    def initial(self, layout, options):
        state = initial(layout, options)
        for k, v in self.regulator.initial(layout).items():
            state["choice." + k] = (
                v.unsqueeze(2).expand(*layout.shape, options, *v.shape[2:]).clone()
            )
        return state

    @staticmethod
    def local(memory):
        return {
            k.removeprefix("choice."): v
            for k, v in memory.items()
            if k.startswith("choice.")
        }

    def forward(self, memory, payoff, draw):
        used, last = evidence(memory, payoff)
        if draw.shape != payoff.shape:
            raise ValueError("Supply one uniform draw per body")
        frame = torch.stack((used, last[..., None].expand_as(used)), -1)
        state = self.local(memory)
        if self.spec.read == "direct":
            state["pool"] = torch.zeros_like(state["pool"])
        state = self.regulator(frame, state)
        if self.spec.read == "direct":
            state["pool"] = torch.zeros_like(state["pool"])
            levels = state["drive"]
        else:
            levels = state["pool"]
        logits = 6 * self.score(levels - 0.5).squeeze(-1)
        probability = logits.softmax(-1)
        choice = categorical(probability, draw)
        logp = logits.log_softmax(-1)
        baseline = torch.cat((last[..., None], levels.mean(-2), levels.amax(-2)), -1)
        updated = {
            "actor": logits,
            "experienced": torch.ones_like(memory["experienced"]),
            **{"choice." + k: v for k, v in state.items()},
        }
        return (
            choice,
            updated,
            {
                "log_prob": logp.gather(-1, choice[..., None]).squeeze(-1),
                "value": self.critic(baseline.detach()).squeeze(-1),
                "entropy": -(probability * logp).sum(-1),
                "levels": levels,
            },
        )


class SampleValues(nn.Module):
    """Softmax over separate exponential averages of the observed outcomes."""

    def __init__(self, *, rate=0.5, scale=8.0, prior=1.0):
        super().__init__()
        if (
            not all(math.isfinite(v) for v in (rate, scale, prior))
            or not 0 < rate <= 1
            or scale <= 0
        ):
            raise ValueError("Use bounded learning and a positive inverse temperature")
        self.rate, self.scale, self.prior = rate, scale, prior

    def initial(self, layout, options):
        return {
            **initial(layout, options),
            "estimates": layout.full(self.prior, options),
        }

    def forward(self, memory, payoff, draw):
        used, last = evidence(memory, payoff)
        values = memory["estimates"]
        values = values + self.rate * used * (last[..., None] - values)
        logits = self.scale * (values - self.prior)
        choice = categorical(logits.softmax(-1), draw)
        return (
            choice,
            {
                "estimates": values,
                "experienced": torch.ones_like(memory["experienced"]),
                "actor": logits,
            },
            {},
        )
