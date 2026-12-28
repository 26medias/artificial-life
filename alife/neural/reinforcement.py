"""A private linear actor and critic updated from the next bodily reading."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from alife.core import Layout
from alife.neural.sites import categorical


@dataclass(frozen=True)
class TraceRates:
    """Learning constants for an individual, independent of its sensors and actions."""

    actor: float = 0.25
    critic: float = 0.10
    discount: float = 0.8
    trace: float = 0.65
    retention: float = 1.0
    max_norm: float = 8.0

    def __post_init__(self):
        if (
            not all(math.isfinite(v) for v in vars(self).values())
            or min(self.actor, self.critic) < 0
            or self.max_norm <= 0
            or any(not 0 <= p <= 1 for p in (self.discount, self.trace, self.retention))
        ):
            raise ValueError("Invalid private learning rates")


class PrivateActorCritic(nn.Module):
    """Categorical action learning with accumulating eligibility traces.

    Every weight, previous prediction and trace belongs to one life. The input
    reward is a measurement of the preceding transition. A newborn's first
    reading has no associated action so it is ignored. A dead individual has
    no next decision and no terminal update to transmit to anyone else.

    The caller supplies local features for each possible action, a vector of
    critic features, and optional shared logits. No optimization step, world
    state, batch normalization or cross-individual signal is needed.
    """

    def __init__(self, policy_width: int, value_width: int, rates=TraceRates()):
        super().__init__()
        if min(policy_width, value_width) < 1:
            raise ValueError("Use at least one feature per readout")
        self.width, self.values = policy_width, value_width
        self.rates = rates

    def initial(self, layout: Layout):
        return {
            "actor": layout.zeros(self.width),
            "critic": layout.zeros(self.values),
            "actor_trace": layout.zeros(self.width),
            "critic_trace": layout.zeros(self.values),
            "prediction": layout.zeros(),
            "experienced": layout.zeros(dtype=torch.bool),
        }

    def _limit(self, weights):
        size = weights.norm(dim=-1, keepdim=True)
        return weights / (size / self.rates.max_norm).clamp_min(1.0)

    @staticmethod
    def _sample(theta, choices, draw, prior, learn):
        shape = theta.shape[:2]
        if (
            draw.shape != shape
            or choices.ndim != 4
            or choices.shape[:2] != shape
            or choices.shape[-2] < 1
            or choices.shape[-1] != theta.shape[-1]
            or (prior is not None and prior.shape != choices.shape[:-1])
        ):
            raise ValueError("Use one set of possible actions and one draw per body")
        logits = (theta.unsqueeze(-2) * choices).sum(-1)
        if prior is not None:
            logits = logits + prior
        probability = logits.softmax(-1)
        action = categorical(probability, draw)
        score = None
        if learn:
            index = action[..., None, None].expand(*shape, 1, theta.shape[-1])
            selected = choices.gather(-2, index).squeeze(-2)
            expected = (probability[..., None] * choices).sum(-2)
            # Exact log-softmax gradient with respect to private actor weights.
            score = selected - expected
        return action, probability, score

    def _actions(self, theta, choices, draw, prior, learn):
        action, probability, score = self._sample(theta, choices, draw, prior, learn)
        return action, {"probability": probability}, score

    def forward(
        self,
        state,
        choices,
        features,
        reward,
        draw,
        *,
        prior=None,
        gain=None,
        actor_gain=None,
        retention=None,
        learn=True,
    ):
        """Update on the previous action, then sample and remember a new one.

        choices has shape [world, slot, action, policy_width]. features is
        [world, slot, value_width]. gain optionally scales learning per body.
        actor_gain optionally scales the actor update per coefficient,
        after any common gain, leaving the critic unchanged. Retention
        can vary per body and decision, clipped to [0, 1].
        A frozen readout clears eligibility, so resuming cannot assign a
        later change in reserve to an old decision.
        """
        shape = reward.shape
        if (
            len(shape) != 2
            or features.shape != (*shape, self.values)
            or (gain is not None and gain.shape != shape)
            or (retention is not None and retention.shape != shape)
        ):
            raise ValueError("Supply one learning problem per world and slot")
        h = self.rates
        theta, w = state["actor"], state["critic"]
        trace_a, trace_v = state["actor_trace"], state["critic_trace"]
        valid = state["experienced"]
        if (
            theta.shape != (*shape, self.width)
            or w.shape != features.shape
            or trace_a.shape != theta.shape
            or (actor_gain is not None and actor_gain.shape != theta.shape)
            or trace_v.shape != w.shape
            or valid.shape != shape
            or valid.dtype != torch.bool
            or state["prediction"].shape != shape
        ):
            raise ValueError("Incompatible private memory")
        previous = state["prediction"]
        current = (w * features).sum(-1)
        error = torch.where(valid, reward + h.discount * current - previous, 0.0)
        if learn:
            change = error if gain is None else error * gain
            factor = h.retention if retention is None else retention.clamp(0, 1)
            keep = 1 - valid.to(features.dtype) * (1 - factor)
            update = (h.actor * change)[..., None] * trace_a
            if actor_gain is not None:
                update = update * actor_gain
            theta = self._limit(keep[..., None] * theta + update)
            w = self._limit(
                keep[..., None] * w + (h.critic * change)[..., None] * trace_v
            )
        action, probabilities, score = self._actions(theta, choices, draw, prior, learn)
        value = (w * features).sum(-1)
        if learn:
            decay = h.discount * h.trace
            memory = {
                "actor": theta,
                "critic": w,
                "actor_trace": decay * trace_a + score,
                "critic_trace": decay * trace_v + features,
                "prediction": value,
                "experienced": torch.ones_like(valid),
            }
        else:
            memory = {
                "actor": theta,
                "critic": w,
                "actor_trace": torch.zeros_like(theta),
                "critic_trace": torch.zeros_like(w),
                "prediction": torch.zeros_like(value),
                "experienced": torch.zeros_like(valid),
            }
        return (
            action,
            memory,
            {
                "error": error,
                **probabilities,
                "value": value,
            },
        )


class FactoredActorCritic(PrivateActorCritic):
    """Simultaneous categorical actions with a shared private critic.

    Supply an ordered mapping from actuator names to feature widths. At a
    decision, choices and draws are mappings with exactly those names. A
    shared prior may contribute logits for any subset. The actor is one
    concatenated vector in the declared order. Its gradient is the sum of
    the scores for the independent distributions in disjoint coordinates.
    Learning, decay and the norm constraint apply to the entire policy.
    """

    def __init__(self, widths: Mapping[str, int], value_width: int, rates=TraceRates()):
        if not widths or any(
            not isinstance(k, str) or not k or not isinstance(n, int) or n < 1
            for k, n in widths.items()
        ):
            raise ValueError("Declare named actuators with positive feature widths")
        super().__init__(sum(widths.values()), value_width, rates)
        self.widths = dict(widths)

    def parts(self, vector):
        """Return views of private weights or traces, one per actuator."""
        return dict(
            zip(self.widths, vector.split(tuple(self.widths.values()), -1), strict=True)
        )

    def expand_gains(self, gains):
        """Expand one scalar per actuator to its own block of coefficients."""
        if gains.ndim != 3 or gains.shape[-1] != len(self.widths):
            raise ValueError("Expected [world, slot, actuator] gains in policy order")
        return torch.cat(
            [
                v.expand(-1, -1, width)
                for v, width in zip(
                    gains.split(1, -1), self.widths.values(), strict=True
                )
            ],
            -1,
        )

    def _actions(self, theta, choices, draw, prior, learn):
        if prior is None:
            prior = {}
        if (
            not all(isinstance(item, Mapping) for item in (choices, draw, prior))
            or choices.keys() != self.widths.keys()
            or draw.keys() != self.widths.keys()
            or not prior.keys() <= self.widths.keys()
        ):
            raise ValueError("Supply choices and draws for each declared actuator")
        actions, signals, scores = {}, {}, []
        for key, weights in self.parts(theta).items():
            action, probability, score = self._sample(
                weights, choices[key], draw[key], prior.get(key), learn
            )
            actions[key] = action
            signals[key + "_probability"] = probability
            if learn:
                scores.append(score)
        return actions, signals, torch.cat(scores, -1) if learn else None
