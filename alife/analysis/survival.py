"""A hindsight survival bound when future opportunities are independent of action."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Hindsight:
    """Per-step values for states on the measured path, including a fatal step."""

    possible: Tensor
    chosen: Tensor
    avoidable: Tensor

    @property
    def lost(self) -> Tensor:
        return self.possible - self.chosen


def hindsight(
    successors: Tensor, available: Tensor, path: Tensor, choices: Tensor
) -> Hindsight:
    """Allocate the gap to perfect foresight to actions on the actual path.

    successors[s, a] is the next state or -1 for death. available[t, ..., a]
    is a fixed action mask independent of past choices and state. path contains
    one more state than there are decisions. The payoff is one for each step
    survived. The observer sees the entire schedule. No data goes to the actor.

    Keep just one value per hypothetical state and life while scanning backward.
    Record comparisons only at the states the body visited. A selected action
    earns one plus the best remaining future if it permits survival, else zero.
    """
    if (
        successors.ndim != 2
        or choices.ndim < 1
        or choices.numel() == 0
        or min(successors.shape) < 1
        or path.shape != (len(choices) + 1, *choices.shape[1:])
        or available.shape != (*choices.shape, successors.shape[1])
        or available.dtype != torch.bool
        or any(t.dtype != torch.long for t in (successors, choices, path))
        or any(t.device != choices.device for t in (successors, available, path))
    ):
        raise ValueError(
            "Supply integer transitions, paths and choices with a boolean action mask"
        )
    n, k = successors.shape
    if (
        successors.min() < -1
        or successors.max() >= n
        or path.min() < -1
        or path.max() >= n
        or choices.min() < 0
        or choices.max() >= k
        or not available.any(-1).all()
    ):
        raise ValueError("Unknown state, action or empty menu")
    live = path[:-1] >= 0
    index = path[:-1].clamp_min(0)
    observed = successors[index, choices]
    if (
        not torch.equal(observed.masked_fill(~live, -1), path[1:])
        or (live & ~available.gather(-1, choices[..., None]).squeeze(-1)).any()
    ):
        raise ValueError("Observed path contradicts the schedule or body dynamics")

    following = choices.new_zeros((*choices.shape[1:], n))
    possible, chosen = torch.empty_like(choices), torch.empty_like(choices)
    targets = successors.clamp_min(0)
    viable = successors >= 0
    for t in reversed(range(len(choices))):
        returns = (following[..., targets] + 1) * viable
        here = returns.gather(
            -2, index[t][..., None, None].expand(*index[t].shape, 1, k)
        ).squeeze(-2)
        actual = here.gather(-1, choices[t][..., None]).squeeze(-1)
        following = (returns * available[t].unsqueeze(-2)).amax(-1)
        best = following.gather(-1, index[t][..., None]).squeeze(-1)
        possible[t] = best * live[t]
        chosen[t] = actual * live[t]

    lost = possible - chosen
    if lost.min() < 0 or not torch.equal(
        lost.sum(0) + (path[1:] >= 0).sum(0), possible[0]
    ):
        raise ValueError("Survival losses do not account for the entire gap")
    return Hindsight(possible, chosen, (possible > 0) & (chosen == 0))
