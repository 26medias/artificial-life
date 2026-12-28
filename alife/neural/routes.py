"""Acquire a graph of sensory transitions and value it using current needs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from alife.core import Controller, Decision, select


@dataclass(frozen=True)
class MapSpec:
    width: int = 5
    capacity: int = 32
    outcomes: int = 2
    match: float = 0.96
    discount: float = 0.8
    depth: int = 6

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n < 1
                for n in (self.width, self.capacity, self.outcomes, self.depth)
            )
            or not -1 <= self.match <= 1
            or not 0 <= self.discount <= 1
        ):
            raise ValueError("Invalid memory, matching or planning parameters")


class TransitionMemory(nn.Module):
    """Bounded, private sensory prototypes with one outgoing edge per action.

    Only the latest outcome and destination for a known pair are retained.
    Memory addresses refer to the individual's own records. No location
    identifier, global structure or world object enters this module.
    """

    def __init__(self, actions, spec=MapSpec()):
        super().__init__()
        if type(actions) is not int or actions < 1:
            raise ValueError("A body must have at least one motor command")
        self.actions, self.spec = actions, spec

    def initial(self, layout):
        s = self.spec
        return {
            "keys": layout.zeros(s.capacity, s.width),
            "count": layout.zeros(dtype=torch.long),
            "next_free": layout.zeros(dtype=torch.long),
            "destinations": layout.full(-1, s.capacity, self.actions, dtype=torch.long),
            "consequences": layout.zeros(s.capacity, self.actions, s.outcomes),
            "cursor": layout.full(-1, dtype=torch.long),
            "command": layout.full(-1, dtype=torch.long),
        }

    def observe(self, state, embedding, outcomes):
        """Close the previous transition and return the new current record."""
        spec = self.spec
        count = state["count"]
        if (
            embedding.shape != (*count.shape, spec.width)
            or outcomes.shape != (*count.shape, spec.outcomes)
            or state["destinations"].shape
            != (*count.shape, spec.capacity, self.actions)
        ):
            raise ValueError(
                "Use one code and one measured outcome vector per individual"
            )
        device = embedding.device
        key = F.normalize(embedding, dim=-1, eps=1e-6)
        slots = torch.arange(spec.capacity, device=device)
        known = slots < count[..., None]
        similarities = (state["keys"] * key.unsqueeze(-2)).sum(-1)
        best, index = similarities.masked_fill(~known, -2).max(-1)
        novel = best < spec.match
        here = torch.where(novel, state["next_free"], index)
        new = novel[..., None] & (slots == here[..., None])
        keys = select(new, key.unsqueeze(-2).expand_as(state["keys"]), state["keys"])

        # Replacing an address must not silently redirect older routes.
        edge = state["destinations"]
        incoming = novel[..., None, None] & (edge == here[..., None, None])
        clear = incoming | new[..., None]
        edge = edge.masked_fill(clear, -1)
        pulses = select(~clear, state["consequences"])
        starts = (slots == state["cursor"][..., None]) & ~new
        actions = torch.arange(self.actions, device=device)
        used = actions == state["command"][..., None]
        write = starts.unsqueeze(-1) & used.unsqueeze(-2)
        edge = torch.where(write, here[..., None, None], edge)
        pulses = torch.where(write[..., None], outcomes[..., None, None, :], pulses)
        return {
            "keys": keys,
            "count": (count + novel).clamp_max(spec.capacity),
            "next_free": (state["next_free"] + novel) % spec.capacity,
            "destinations": edge,
            "consequences": pulses,
            "cursor": here,
            "command": torch.full_like(here, -1),
        }

    def scores(self, state, values, *, depth=None, rewired=False):
        """Back up the best discounted individual outcome over known links.

        The aim is a first arrival. An immediate reward competes with the
        continuation instead of adding to it on every trip around a loop.
        """
        depth = self.spec.depth if depth is None else depth
        if (
            type(depth) is not int
            or depth < 1
            or values.shape != (*state["count"].shape, self.spec.outcomes)
        ):
            raise ValueError("Use a positive horizon and a value per outcome")
        edge = state["destinations"]
        linked = edge >= 0
        target = edge.clamp_min(0)
        if rewired:
            target = (target + 1) % state["count"][..., None, None].clamp_min(1)
        target = target.flatten(-2)
        immediate = (state["consequences"] * values[..., None, None, :]).sum(-1)
        score = immediate
        for _ in range(depth - 1):
            best = score.amax(-1)
            future = best.gather(-1, target).reshape_as(edge)
            score = torch.maximum(immediate, self.spec.discount * future * linked)
        address = state["cursor"][..., None, None].expand(
            *values.shape[:-1], 1, self.actions
        )

        def read(table):
            return table.gather(-2, address.clamp_min(0)).squeeze(-2)

        return read(immediate), read(score)

    def forecast(self, state):
        """Predict the result of the last command using only the old records.

        Read before calling observe. A missing link is a withheld prediction.
        The returned key is the destination prototype as stored by the body.
        """
        cursor = state["cursor"]
        command = state["command"]
        index = cursor * self.actions + command
        dest = (
            state["destinations"]
            .flatten(-2)
            .gather(-1, index.clamp_min(0)[..., None])
            .squeeze(-1)
        )
        known = (cursor >= 0) & (command >= 0) & (dest >= 0)
        address = dest.clamp_min(0)[..., None, None].expand(
            *dest.shape, 1, self.spec.width
        )
        key = state["keys"].gather(-2, address).squeeze(-2)
        return select(known, key), known


POLICIES = ("plan", "immediate", "rewired", "random")


class RouteController(Controller):
    """Use a sensory encoder, transition memory and empty store fractions."""

    def __init__(
        self, encoder, actions, spec=MapSpec(), *, policy="plan", context=None
    ):
        super().__init__()
        if policy not in POLICIES:
            raise ValueError("Unknown planning intervention")
        self.encoder = encoder
        if context is not None and (
            context.width != spec.width or context.actions != actions
        ):
            raise ValueError("Motor or memory dimension disagrees with sensory context")
        self.context = context
        self.map = TransitionMemory(actions, spec)
        self.policy = policy

    def initial(self, layout, genes):
        state = self.map.initial(layout)
        if self.context is not None:
            state.update(self.context.initial(layout))
        return state

    def evaluate(self, observations, memory, encoding):
        """Update recognition and propose scores without committing a command."""
        key = encoding if self.context is None else self.context.key(memory, encoding)
        state = self.map.observe(memory, key, observations["intake"])
        immediate, scores = self.map.scores(
            state,
            1 - observations["internal"],
            depth=1 if self.policy in ("immediate", "random") else self.map.spec.depth,
            rewired=self.policy == "rewired",
        )
        if self.policy == "random":
            scores = torch.zeros_like(scores)
        return state, immediate, scores

    @staticmethod
    def choose(scores, rng):
        tie = scores == scores.amax(-1, keepdim=True)
        draw = rng.uniform(*scores.shape, dtype=scores.dtype)
        return draw.masked_fill(~tie, -1).argmax(-1)

    def commit(self, memory, state, encoding, choice):
        """Remember the action the body executed, including external overrides."""
        updated = {**state, "command": choice}
        if self.context is not None:
            updated.update(self.context.remember(memory, encoding, choice))
        return updated

    def forward(self, observations, memory, genes, rng):
        encoding = self.encoder.encode(observations["texture"])
        state, immediate, scores = self.evaluate(observations, memory, encoding)
        choice = self.choose(scores, rng)
        return Decision(
            {"motor": choice},
            self.commit(memory, state, encoding, choice),
            {
                "code": encoding,
                "immediate": immediate,
                "scores": scores,
                "record": state["cursor"],
            },
        )


class RouteBank(Controller):
    """Route proposals from memories observing the same physical commands."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        if not self.members:
            raise ValueError("Use at least one memory")
        first = self.members[0]
        if any(
            not isinstance(m, RouteController)
            or m.encoder is not first.encoder
            or m.map.actions != first.map.actions
            or m.map.spec.outcomes != first.map.spec.outcomes
            for m in self.members
        ):
            raise ValueError("Use a common encoder, command set and intake channels")

    @staticmethod
    def put(state, i, record):
        state.update({f"{i}.{k}": v for k, v in record.items()})

    @staticmethod
    def get(state, i):
        prefix = f"{i}."
        return {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }

    def initial_members(self, layout, genes, state):
        for i, m in enumerate(self.members):
            self.put(state, i, m.initial(layout, genes))
        return state

    def propose(self, observations, memory):
        code = self.members[0].encoder.encode(observations["texture"])
        parts = []
        for i, m in enumerate(self.members):
            old = self.get(memory, i)
            parts.append((old, *m.evaluate(observations, old, code)))
        return code, parts

    def enact(self, parts, code, state, chosen, rng, signals):
        """Sample once and send the same efference copy to every member."""

        def read(index):
            rows = torch.stack([part[index] for part in parts], -2)
            address = chosen[..., None, None].expand(*chosen.shape, 1, rows.shape[-1])
            return rows.gather(-2, address).squeeze(-2)

        scores = read(3)
        command = RouteController.choose(scores, rng)
        for i, m in enumerate(self.members):
            old, updated, _, _ = parts[i]
            self.put(state, i, m.commit(old, updated, code, command))

        return Decision(
            {"motor": command},
            state,
            {
                "code": code,
                "scores": scores,
                "immediate": read(2),
                "expert": chosen,
                **signals,
            },
        )
