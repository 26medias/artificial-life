"""Private outcome forecasts under several learned sensory comparisons."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from alife.core import Layout, select


@dataclass(frozen=True)
class Evidence:
    channels: int
    outcomes: int = 2
    heads: int = 4
    width: int = 8
    count: int = 8
    precision: float = 18.0
    prior: float = 0.08

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n <= 0
                for n in (
                    self.channels,
                    self.outcomes,
                    self.heads,
                    self.width,
                    self.count,
                )
            )
            or self.outcomes < 2
            or self.width < 2
            or not 0 < self.precision < math.inf
            or not 0 < self.prior < math.inf
        ):
            raise ValueError("Invalid sensory dimensions, memory size or prior")


@dataclass(frozen=True)
class Event:
    """Pre-write measurements for one outcome in each active slot."""

    code: torch.Tensor
    value: torch.Tensor
    valid: torch.Tensor
    prediction: torch.Tensor
    support: torch.Tensor
    quality: torch.Tensor


class PredictiveMemory(nn.Module):
    """Compare a new measurement to the same events in several embeddings.

    Each head supplies its own conditional distribution over outcomes. At
    contact, grade its prediction before writing the new record. Accumulated
    log scores set the mixture for future queries. Only successful writes
    advance either the bounded record store or its running scores.
    """

    def __init__(self, spec: Evidence):
        super().__init__()
        self.spec = spec
        self.project = nn.Linear(spec.channels, spec.heads * spec.width)

    def initial(self, layout: Layout):
        s = self.spec
        return {
            "codes": layout.zeros(s.heads, s.count, s.width),
            "values": layout.zeros(s.count, s.outcomes),
            "valid": layout.zeros(s.count, dtype=torch.bool),
            "scores": layout.zeros(s.heads),
        }

    def encode(self, signal):
        """[batch..., observations, channels] to [batch..., heads, observations, width]."""
        codes = self.project(signal).tanh()
        codes = codes.unflatten(-1, (self.spec.heads, self.spec.width))
        return F.normalize(codes.transpose(-3, -2), dim=-1, eps=1e-6)

    def _recall(self, questions, codes, values, allowed):
        affinity = questions @ codes.transpose(-1, -2)
        match = ((affinity.clamp_max(1) - 1) * self.spec.precision).exp() * allowed
        mass = match.sum(-1, keepdim=True)
        prior = self.spec.prior
        mean = (match @ values.unsqueeze(-3) + prior / self.spec.outcomes) / (
            mass + prior
        )
        return mean, mass / (mass + prior)

    @staticmethod
    def _combine(prediction, strength, scores):
        weights = scores.softmax(-1).transpose(-2, -1).unsqueeze(-1)
        return ((prediction * weights).sum(-3), (strength * weights).sum(-3))

    @staticmethod
    def availability(memory):
        usable = memory["valid"]
        if "strength" in memory:
            usable = usable * memory["strength"]
        return usable[..., None, None, :]

    def forward(self, signal, memory, *, fixed=False):
        """Read [world, slot, query, channel] without making a new record."""
        prediction, strength = self._recall(
            self.encode(signal),
            memory["codes"],
            memory["values"],
            self.availability(memory),
        )
        scores = memory["scores"]
        if fixed:
            scores = torch.zeros_like(scores)
        return self._combine(prediction, strength, scores.unsqueeze(-2))

    def assess(self, memory, signal, outcome, active):
        """Predict the observed outcome from older contacts only."""
        if (
            active.dtype != torch.bool
            or signal.shape != (*active.shape, self.spec.channels)
            or outcome.shape != (*active.shape, self.spec.outcomes)
            or memory["scores"].shape[:-1] != active.shape
        ):
            raise ValueError(
                "One sensory measurement, outcome and mask per individual are required"
            )
        code = self.encode(signal.unsqueeze(-2))
        guess, support = self._recall(
            code, memory["codes"], memory["values"], self.availability(memory)
        )
        outcome = outcome.to(signal)
        norm = outcome.sum(-1, keepdim=True)
        valid = active & (norm.squeeze(-1) > 0)
        value = outcome / norm.clamp_min(torch.finfo(outcome.dtype).tiny)
        quality = (guess.squeeze(-2).log() * value.unsqueeze(-2)).sum(-1)
        return Event(
            code, value, valid, guess.squeeze(-2), support.squeeze(-2), quality
        )

    @staticmethod
    def remember(memory, event):
        code, value, valid = event.code, event.value, event.valid
        scores = memory["scores"] + event.quality
        # The common shift leaves mixture weights unchanged.
        scores = scores - scores.amax(-1, keepdim=True)
        return {
            "codes": select(
                valid,
                torch.cat([code, memory["codes"][..., :-1, :]], -2),
                memory["codes"],
            ),
            "values": select(
                valid,
                torch.cat([value.unsqueeze(-2), memory["values"][..., :-1, :]], -2),
                memory["values"],
            ),
            "valid": select(
                valid,
                torch.cat([valid.unsqueeze(-1), memory["valid"][..., :-1]], -1),
                memory["valid"],
            ),
            "scores": select(valid, scores, memory["scores"]),
        }

    def write(self, memory, signal, outcome, active):
        """Write one local event per active body using nonnegative outcome counts."""
        return self.remember(memory, self.assess(memory, signal, outcome, active))

    def predict_sequence(self, cues, contacts, effects, *, fixed=False):
        """Vectorized forecasts before each event, equivalent to read then write.

        Every timestep represents one contact. cues and contacts are matching
        sensory modalities. Effects are counts over outcomes. An online policy
        can instead spend any number of ticks between writes.
        """
        if (
            cues.shape != contacts.shape
            or cues.ndim < 2
            or cues.shape[-1] != self.spec.channels
            or effects.shape != (*cues.shape[:-1], self.spec.outcomes)
            or not cues.shape[-2]
        ):
            raise ValueError("Match one cue, contact and outcome to each event")
        effects = effects.to(cues)
        if (
            not effects.isfinite().all()
            or (effects < 0).any()
            or (effects.sum(-1) <= 0).any()
        ):
            raise ValueError("Use positive total outcome counts at every contact")
        codes = self.encode(contacts)
        t = torch.arange(cues.shape[-2], device=cues.device)
        distance = t[:, None] - t[None, :]
        allowed = (distance > 0) & (distance <= self.spec.count)
        values = effects / effects.sum(-1, keepdim=True).clamp_min(
            torch.finfo(effects.dtype).tiny
        )
        guess, _ = self._recall(codes, codes, values, allowed)
        reward = (guess.log() * values.unsqueeze(-3)).sum(-1).transpose(-1, -2)
        previous = F.pad(reward[..., :-1, :].cumsum(-2), (0, 0, 1, 0))
        estimate, strength = self._recall(self.encode(cues), codes, values, allowed)
        if fixed:
            previous = torch.zeros_like(previous)
        forecast, support = self._combine(estimate, strength, previous)
        return forecast, support, previous.softmax(-1)
