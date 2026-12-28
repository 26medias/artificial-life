"""Explicit state for private event recall and lifetime neural adaptation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from alife.core import Layout, masked, select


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

    def limit(self, records, capacity):
        """Retain at most a private integer number of the newest entries.

        Clear payloads as well as occupancy. A subsequent increase in expressed
        capacity cannot reveal the overwritten history of a smaller store.
        """
        used = records["occupied"]
        if capacity.shape != used.shape[:-1] or capacity.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Expected one integer capacity per memory")
        seats = torch.arange(self.count, device=capacity.device)
        return masked(records, seats < capacity.unsqueeze(-1))

    def forward(self, queries, state):
        cosine = queries @ state["keys"].transpose(-1, -2)
        scores = (cosine.clamp_max(1) - 1) * self.scale - self.penalty
        weight = scores.exp() * state["occupied"].unsqueeze(-2)
        if "strength" in state:
            weight = weight * state["strength"].unsqueeze(-2)
        total = weight.sum(-1, keepdim=True)
        # A constant empty memory competes with poor matches.
        evidence = (weight @ state["effects"]) / (0.1 + total)
        return torch.cat([evidence, total / (0.1 + total)], -1)


class Associations(Episodes):
    """A bounded private dictionary addressed by normalized sensory embeddings.

    Merge a similar key or insert a new association. Entries are ordered by
    last write. Reads never refresh the order. Routing is discrete, while
    gradients can pass through retained keys, values and soft reads.
    """

    def __init__(
        self,
        keys,
        values,
        count,
        *,
        match=0.9,
        rate=1.0,
        scale=32.0,
        recency=0.0,
        weighted=False,
    ):
        super().__init__(keys, values, count, scale=scale, recency=recency)
        if not 0 < match <= 1 or not 0 < rate <= 1:
            raise ValueError("Match threshold and update rate must lie in (0, 1]")
        self.weighted = weighted
        self.match = match
        self.rate = rate
        self.register_buffer("ranks", torch.arange(count - 1), persistent=False)

    def initial(self, layout: Layout):
        state = super().initial(layout)
        if self.weighted:
            state["strength"] = layout.zeros(self.count)
        return state

    def write(self, state, key, effect, valid):
        # Unit keys and occupied rows are the only inputs to write routing.
        similarity = (state["keys"] * key.unsqueeze(-2)).sum(-1)
        score, best = similarity.masked_fill(~state["occupied"], -2).max(-1)
        matched = score >= self.match
        drop = torch.where(matched, best, self.count - 1)
        # The new first entry displaces the matched key, or the oldest row.
        keep = self.ranks + (self.ranks >= drop.unsqueeze(-1))
        if self.rate < 1:

            def blend(name, x):
                old = (
                    state[name]
                    .gather(
                        -2, best[..., None, None].expand(*best.shape, 1, x.shape[-1])
                    )
                    .squeeze(-2)
                )
                update = torch.lerp(old, x, self.rate)
                if name == "keys":
                    update = F.normalize(update, dim=-1, eps=1e-6)
                return select(matched, update, x)

            key = blend("keys", key)
            effect = blend("effects", effect)

        def insert(name, x):
            old = state[name]
            order = keep
            if x.ndim > valid.ndim:
                order = keep.unsqueeze(-1).expand(*keep.shape, x.shape[-1])
            tail = old.gather(valid.ndim, order)
            updated = torch.cat([x.unsqueeze(valid.ndim), tail], valid.ndim)
            return select(valid, updated, old)

        out = {
            "keys": insert("keys", key),
            "effects": insert("effects", effect),
            "occupied": insert("occupied", valid),
        }
        if self.weighted:
            out["strength"] = insert("strength", torch.ones_like(key[..., 0]))
        return out


def delta_update(weights: Tensor, key: Tensor, target: Tensor, rate: Tensor) -> Tensor:
    """One private prediction-error update, with one scalar rate per body.

    A target can come from a second receptor array or from later feedback.
    With unit keys and rates in [0, 1] the prediction on this key moves
    toward the target without overshoot. The caller handles decay and gating.
    """
    if (
        min(key.ndim, target.ndim) < 1
        or key.shape[:-1] != target.shape[:-1]
        or weights.shape != (*key.shape, target.shape[-1])
        or rate.shape != key.shape[:-1]
    ):
        raise ValueError("Supply matching private weights, key, target and rate")
    prediction = (key.unsqueeze(-2) @ weights).squeeze(-2)
    change = key.unsqueeze(-1) * ((target - prediction) * rate.unsqueeze(-1)).unsqueeze(
        -2
    )
    return weights + change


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
        rate = (self.gate(context) + bias).sigmoid().squeeze(-1) * valid
        return delta_update(previous, key, target, rate), rate

    def forward(self, queries, weights):
        return queries @ weights
