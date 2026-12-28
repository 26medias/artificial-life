"""Observer and finite-horizon reference for a voluntary binary sampling task.

The reference sees only past contact outcomes. It assumes known transition
and emission probabilities, fresh independent offerings given a two-state
environment, a single port and no action cost. It supplies no policy inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Observer:
    reliable: float
    switch: float

    def __post_init__(self):
        if not 0.5 <= self.reliable <= 1 or not 0 <= self.switch <= 1:
            raise ValueError("Invalid emission or transition probability")

    def chance(self, prior):
        return (1 - self.reliable) + (2 * self.reliable - 1) * prior

    def advance(self, belief):
        return self.switch + (1 - 2 * self.switch) * belief

    def branches(self, prior):
        prob = self.chance(prior)
        after_gain = prior * self.reliable / prob.masked_fill(prob == 0, 1.0)
        after_harm = (
            prior * (1 - self.reliable) / (1 - prob).masked_fill(prob == 1, 1.0)
        )
        return prob, *(self.advance(v) for v in (prior, after_gain, after_harm))

    def filter(self, feedback):
        """Infer pre-decision regime odds from time-major pairs [gain, harm]."""
        if (
            feedback.ndim < 2
            or not feedback.shape[0]
            or feedback.shape[-1] != 2
            or not ((feedback == 1) | (feedback == 0)).all()
            or (feedback.sum(-1) > 1).any()
        ):
            raise ValueError("Use unambiguous binary feedback or two zeros for refusal")
        belief = torch.full_like(feedback[0, ..., 0], 0.5, dtype=torch.float64)
        prior = []
        for pair in feedback:
            prior.append(belief)
            _, skip, gain, harm = self.branches(belief)
            belief = torch.where(
                pair[..., 0].bool(), gain, torch.where(pair[..., 1].bool(), harm, skip)
            )
        return torch.stack(prior)

    def solve(self, steps, *, intervals=32768):
        """Undiscounted unit contact benefits. Linear interpolation over beliefs."""
        if min(steps, intervals) < 1:
            raise ValueError("Use a positive horizon and interval count")
        grid = torch.linspace(0, 1, intervals + 1, dtype=torch.float64)
        chance, skip, gain, harm = self.branches(grid)
        values = [torch.zeros_like(grid)]
        for _ in range(steps):
            last = values[-1]
            sample = (
                2 * chance
                - 1
                + chance * interpolate(last, gain)
                + (1 - chance) * interpolate(last, harm)
            )
            values.append(torch.maximum(sample, interpolate(last, skip)))
        return torch.stack(values)

    def action_value(self, prior, table):
        """Expected remaining sum if we first accept or refuse, then act optimally."""
        if len(table) != len(prior) + 1:
            raise ValueError("Value table must cover the entire episode")
        chance, skip, gain, harm = self.branches(prior)
        next_values = table[:-1].flip(0)
        yes = (
            2 * chance
            - 1
            + chance * interpolate(next_values, gain)
            + (1 - chance) * interpolate(next_values, harm)
        )
        return interpolate(next_values, skip), yes


def interpolate(values, p):
    if values.ndim not in (1, 2) or (
        values.ndim == 2 and values.shape[0] != p.shape[0]
    ):
        raise ValueError("Use a value curve or one curve per tick")
    index = p.clamp(0, 1) * (values.shape[-1] - 1)
    before = index.long().clamp_max(values.shape[-1] - 2)

    def read(indices):
        if values.ndim == 1:
            return values[indices]
        return values.gather(1, indices.reshape(len(indices), -1)).reshape_as(indices)

    return torch.lerp(read(before), read(before + 1), index - before)


def evaluate(observer, feedback, accept, table):
    """A Bellman residual in units of benefit lost by the present decision.

    Average over the model's current action distribution, conditional on each
    realized history. Intervening on the next action would also change future
    observations. The reference's continuation values account for this.
    """
    belief = observer.filter(feedback)
    if accept.shape != belief.shape or not ((accept >= 0) & (accept <= 1)).all():
        raise ValueError("One probability of accepting per opportunity is required")
    no, yes = observer.action_value(belief, table)
    advantage = yes - no
    potential = observer.chance(belief)
    optimal = advantage > 0
    forced = (potential < 0.5) & optimal
    gap = torch.where(optimal, 1 - accept, accept) * advantage.abs()
    return {
        "prior": belief,
        "benefit": potential,
        "advantage": advantage,
        "information_worth_sampling": forced,
        "regret": gap,
    }
