"""Explicit state for private event recall and lifetime neural adaptation."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from alife.core import Layout, select


class Episodes(nn.Module):
    """Finite recent events, retrieved by cosine similarity and recency.

    Keys are normalized local embeddings. The last output channel is a match
    strength, allowing an empty or unrelated memory to carry no evidence.
    """

    def __init__(self, keys: int, values: int, count: int, *, scale=8.0, recency=0.65):
        super().__init__()
        if min(keys, values, count) < 1 or scale <= 0 or recency < 0:
            raise ValueError("Invalid episodic memory specification")
        self.keys, self.values, self.count = keys, values, count
        self.scale = scale
        self.register_buffer(
            "penalty", torch.arange(count, dtype=torch.float32) * recency
        )

    def initial(self, layout: Layout):
        return {
            "keys": layout.zeros(self.count, self.keys),
            "effects": layout.zeros(self.count, self.values),
            "occupied": layout.zeros(self.count, dtype=torch.bool),
        }

    def write(self, state, key, effect, valid):
        def push(name, x):
            old = state[name]
            axis = valid.ndim
            rest = old.narrow(axis, 0, self.count - 1)
            update = torch.cat((x.unsqueeze(axis), rest), axis)
            return select(valid, update, old)

        return {
            "keys": push("keys", key),
            "effects": push("effects", effect),
            "occupied": push("occupied", valid),
        }

    def forward(self, queries, state):
        cosine = queries @ state["keys"].transpose(-1, -2)
        scores = (cosine.clamp_max(1) - 1) * self.scale - self.penalty
        weight = scores.exp() * state["occupied"].unsqueeze(-2)
        total = weight.sum(-1, keepdim=True)
        # A constant empty memory competes with poor matches.
        evidence = (weight @ state["effects"]) / (0.1 + total)
        return torch.cat([evidence, total / (0.1 + total)], -1)


class PlasticMap(nn.Module):
    """A private linear layer fitted online with a gated delta rule.

    Slow parameters determine update intensity. Fast weights live only in
    organism state. For unit-length keys and rates in [0,1], an update moves
    the prediction on the written key toward the new outcome without overshoot.
    """

    def __init__(self, keys: int, values: int, context: int, *, retention=0.995):
        super().__init__()
        if min(keys, values, context) < 1 or not 0 <= retention <= 1:
            raise ValueError("Invalid plastic layer specification")
        self.keys, self.values = keys, values
        self.retention = retention
        self.gate = nn.Linear(context, 1)

    def initial(self, layout: Layout) -> Tensor:
        return layout.zeros(self.keys, self.values)

    def write(self, weights, key, target, context, valid, bias: Tensor | float = 0.0):
        previous = self.retention * weights
        prediction = (key.unsqueeze(-2) @ previous).squeeze(-2)
        rate = (self.gate(context) + bias).sigmoid() * valid.unsqueeze(-1)
        change = key.unsqueeze(-1) * ((target - prediction) * rate).unsqueeze(-2)
        return previous + change, rate.squeeze(-1)

    def forward(self, queries, weights):
        return queries @ weights
