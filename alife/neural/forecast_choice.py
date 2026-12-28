"""Select a module by its private history of sensory predictions."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from alife.core import Controller, Decision
from alife.neural.routes import RouteController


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


class PredictiveRoutes(Controller):
    """Route proposals from memories observing the same physical commands."""

    def __init__(self, members, threshold=0.96):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.selector = ForecastChoice(len(self.members), threshold)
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

    def initial(self, layout, genes):
        state = self.selector.initial(layout)
        for i, m in enumerate(self.members):
            self.put(state, i, m.initial(layout, genes))
        return state

    def forward(self, observations, memory, genes, rng):
        code = self.members[0].encoder.encode(observations["texture"])
        parts, forecasts, known = [], [], []
        for i, m in enumerate(self.members):
            old = self.get(memory, i)
            guess, valid = m.map.forecast(old)
            # Contextual keys always start with the present sensory code.
            forecasts.append(guess[..., : code.shape[-1]])
            known.append(valid)
            parts.append((old, *m.evaluate(observations, old, code)))
        active = (observations["internal"] < 1).any(-1)
        state, chosen, delta = self.selector(
            memory, torch.stack(forecasts, -2), torch.stack(known, -1), code, active
        )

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
                "assessment": delta,
            },
        )
