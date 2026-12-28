"""Learn how much two proposed action distributions should influence a decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from alife.core import Controller, Decision
from alife.neural.regulation import Regulator, reservoirs
from alife.neural.sites import categorical


@dataclass(frozen=True)
class Gate:
    features: int
    hidden: int = 24
    frames: int = 3
    channels: int = 4
    read: Literal["pool", "direct"] = "pool"

    def __post_init__(self):
        if (
            self.read not in ("pool", "direct")
            or min(self.features, self.hidden, self.frames) < 1
            or self.channels < 2
        ):
            raise ValueError(
                "Use nonempty features, a positive history, and at least two signals"
            )


class Arbiter(nn.Module):
    """A neural drive, a bounded concentration bank and a binary mixture.

    The direct control has exactly the same drive network but neither
    concentration feedback nor accumulation. A critic is used during policy
    optimization only. Its gradient cannot change the gate or either expert.
    """

    def __init__(self, gate: Gate):
        super().__init__()
        self.spec = gate
        self.regulator = Regulator(
            gate.features,
            gate.hidden,
            reservoirs(gate.channels),
            frames=gate.frames,
            period=1,
        )
        self.readout = nn.Linear(gate.channels, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.critic = nn.Sequential(
            nn.Linear(gate.features + gate.channels, gate.hidden),
            nn.Tanh(),
            nn.Linear(gate.hidden, 1),
        )

    def initial(self, layout):
        return self.regulator.initial(layout)

    def forward(self, frame, state):
        if frame.shape != state["history"].shape[:-2] + (self.spec.features,):
            raise ValueError("Expected one feature vector per body")
        if self.spec.read == "direct":
            state = {**state, "pool": torch.zeros_like(state["pool"])}
        result = self.regulator(frame, state)
        if self.spec.read == "direct":
            result["pool"] = torch.zeros_like(result["pool"])
            features = result["drive"]
        else:
            features = result["pool"]
        weight = (4 * self.readout(features - 0.5).squeeze(-1)).sigmoid()
        value = self.critic(torch.cat((frame, features), -1).detach()).squeeze(-1)
        return result, weight, value


def combine(left, right, weight):
    """Convex probabilities with an exact identity for coincident proposals."""
    if (
        left.shape != right.shape
        or left.shape[:-1] != weight.shape
        or left.shape[-1] < 2
    ):
        raise ValueError("Expected matching categorical logits and one weight per body")
    a, b = left.log_softmax(-1), right.log_softmax(-1)
    w = weight.unsqueeze(-1)
    # The selected outputs below remain exact at either endpoint. Keep finite
    # derivatives on all branches even after the sigmoid rounds to 0 or 1.
    tiny = torch.finfo(w.dtype).tiny
    mixed = torch.logaddexp(
        a + w.clamp_min(tiny).log(), b + (1 - w).clamp_min(tiny).log()
    )
    mixed = torch.where(w == 0, b, torch.where(w == 1, a, mixed))
    return torch.where((left == right).all(-1, keepdim=True), a, mixed)


class Arbitration(Controller):
    """Two frozen policies on the same private experience and one trainable gate.

    Each component must expose categorical logits for the same choices. It
    can update recurrent state using observations of its actual body. It must
    not update memory from an unexecuted sample. The shared input adapter
    sees only local observations and the two components' diagnostic signals.
    """

    def __init__(
        self, first, second, sensor, gate: Gate, *, action="motor", fixed=None
    ):
        super().__init__()
        if fixed is not None and not 0 <= fixed <= 1:
            raise ValueError("Expected a fixed weight in [0, 1]")
        self.first = first.requires_grad_(False).eval()
        self.second = second.requires_grad_(False).eval()
        self.sensor = sensor.requires_grad_(False).eval()
        self.gate = Arbiter(gate)
        self.action = action
        self.fixed = fixed

    def train(self, mode=True):
        super().train(mode)
        for part in (self.first, self.second, self.sensor):
            part.eval()
        return self

    @staticmethod
    def pack(a, b, g):
        return {
            prefix + k: v
            for prefix, m in (("a.", a), ("b.", b), ("g.", g))
            for k, v in m.items()
        }

    def initial(self, layout, genes):
        return self.pack(
            self.first.initial(layout, genes),
            self.second.initial(layout, genes),
            self.gate.initial(layout),
        )

    def forward(self, observations, memory, genes, rng):
        def part(prefix):
            return {k[2:]: v for k, v in memory.items() if k.startswith(prefix)}

        with torch.no_grad():
            a = self.first(observations, part("a."), genes, rng.fork("propose"))
            b = self.second(observations, part("b."), genes, rng.fork("propose"))
            features = self.sensor(observations, a.signals, b.signals)
        state, weight, value = self.gate(features, part("g."))
        if self.fixed is not None:
            weight = torch.full_like(weight, self.fixed)
        logp = combine(a.signals["logits"], b.signals["logits"], weight)
        prob = logp.exp()
        draw = rng.uniform(*weight.shape, dtype=weight.dtype)
        choice = categorical(prob, draw)
        return Decision(
            {self.action: choice},
            self.pack(a.memory, b.memory, state),
            {
                "value": value,
                "logits": logp,
                "log_prob": logp.gather(-1, choice[..., None]).squeeze(-1),
                "entropy": -(prob * logp).sum(-1),
                "weight": weight,
                "levels": state["pool"],
                "secretion": state["drive"],
                "features": features,
            },
        )
