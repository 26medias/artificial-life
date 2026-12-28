"""Construct private matching keys from recent sensations and commands."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Lags:
    """At decision t, lag k refers to reading t-k and its outgoing action."""

    readings: tuple[int, ...] = (1,)
    commands: tuple[int, ...] = (1,)

    def __post_init__(self):
        for lags in (self.readings, self.commands):
            if (
                not isinstance(lags, tuple)
                or any(type(i) is not int or i < 1 for i in lags)
                or len(set(lags)) != len(lags)
            ):
                raise ValueError("Supply distinct positive time lags in each channel")

    def width(self, features, actions):
        return features * (1 + len(self.readings)) + actions * len(self.commands)


class SensoryContext(nn.Module):
    """Append selected private samples to a current sensory code.

    Use key before choosing and remember after choosing, once per decision.
    A missing component contributes zeros. Each other component has unit
    norm (except a zero sensory vector). Normalize the concatenation in
    the downstream cosine matcher.
    """

    def __init__(self, features: int, actions: int, lags=Lags()):
        super().__init__()
        if any(type(i) is not int or i < 1 for i in (features, actions)):
            raise ValueError("Use positive sensory and motor dimensions")
        self.features, self.actions, self.lags = features, actions, lags
        self.width = lags.width(features, actions)
        self.register_buffer("motors", torch.arange(actions), persistent=False)

    def initial(self, layout):
        past = {}
        if self.lags.readings:
            past["readings"] = layout.zeros(max(self.lags.readings), self.features)
        if self.lags.commands:
            past["commands"] = layout.full(
                -1, max(self.lags.commands), dtype=torch.long
            )
        return past

    def key(self, state, code):
        if code.shape[-1] != self.features:
            raise ValueError("Wrong number of sensory features")
        parts = [F.normalize(code, dim=-1, eps=1e-6)]
        for lag in self.lags.readings:
            parts.append(state["readings"][..., lag - 1, :])
        for lag in self.lags.commands:
            choice = state["commands"][..., lag - 1, None]
            parts.append((choice == self.motors).to(code.dtype))
        return torch.cat(parts, -1)

    def remember(self, state, code, choice):
        if code.shape != (*choice.shape, self.features) or choice.dtype != torch.long:
            raise ValueError("Use one sensory vector and one integer command per body")
        past = {}
        if self.lags.readings:
            part = F.normalize(code, dim=-1, eps=1e-6)
            past["readings"] = torch.cat(
                (part.unsqueeze(-2), state["readings"][..., :-1, :]), -2
            )
        if self.lags.commands:
            past["commands"] = torch.cat(
                (choice.unsqueeze(-1), state["commands"][..., :-1]), -1
            )
        return past
