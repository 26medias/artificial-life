"""Select a module by its private history of sensory predictions."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from alife.neural.routes import RouteBank


class ForecastChoice(nn.Module):
    """Compare forecasts with new experience, then commit on a supplied signal.

    There is no value, position, body label or reward input. A module that
    has no prediction neither gains nor loses a point. The signal can mark
    a decision lasting several steps. While held high the initial choice
    remains in force, even as the evidence continues to change.
    """

    def __init__(self, modules: int, threshold: float = 0.96):
        super().__init__()
        if type(modules) is not int or modules < 1 or not -1 <= threshold <= 1:
            raise ValueError("Expected modules and a cosine threshold")
        self.count, self.threshold = modules, threshold

    def initial(self, layout):
        return {
            "evidence": layout.zeros(self.count, dtype=torch.long),
            "selected": layout.full(-1, dtype=torch.long),
        }

    def forward(self, state, prediction, available, reading, commit):
        evidence = state["evidence"]
        if (
            evidence.shape != (*reading.shape[:-1], self.count)
            or prediction.shape != (*evidence.shape, reading.shape[-1])
            or available.shape != evidence.shape
            or available.dtype != torch.bool
            or commit.shape != reading.shape[:-1]
            or commit.dtype != torch.bool
            or state["selected"].shape != commit.shape
        ):
            raise ValueError(
                "Use a forecast and availability per module, one reading and trigger per individual"
            )
        expected = F.normalize(prediction, dim=-1, eps=1e-6)
        current = F.normalize(reading, dim=-1, eps=1e-6)
        hit = (expected * current.unsqueeze(-2)).sum(-1) >= self.threshold
        delta = (2 * hit.long() - 1) * available
        evidence = evidence + delta
        old = state["selected"]
        choice = torch.where(old.ge(0) & commit, old, evidence.argmax(-1))
        selected = torch.where(commit, choice, -1)
        return {"evidence": evidence, "selected": selected}, choice, delta


class PredictiveRoutes(RouteBank):
    """Select a readout using the record of predictions from all memories."""

    def __init__(self, members, threshold=0.96):
        super().__init__(members)
        self.selector = ForecastChoice(len(self.members), threshold)

    def initial(self, layout, genes):
        return self.initial_members(layout, genes, self.selector.initial(layout))

    def forward(self, observations, memory, genes, rng):
        code, parts = self.propose(observations, memory)
        forecasts, known = [], []
        for m, part in zip(self.members, parts, strict=True):
            # Use only records from BEFORE the new sensory sample.
            guess, valid = m.map.forecast(part[0])
            forecasts.append(guess[..., : code.shape[-1]])
            known.append(valid)
        active = (observations["internal"] < 1).any(-1)
        state, chosen, delta = self.selector(
            memory, torch.stack(forecasts, -2), torch.stack(known, -1), code, active
        )
        return self.enact(parts, code, state, chosen, rng, {"assessment": delta})
