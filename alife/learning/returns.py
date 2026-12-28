"""Training objectives shared between discrete-action experiments."""

from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def advantages(
    rewards: Tensor,
    values: Tensor,
    *,
    gamma=0.94,
    trace=0.75,
    continues: Tensor | None = None,
    bootstrap: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Time-major generalized advantage estimates with explicit life boundaries.

    continues[t] is false if a life terminates on action t. A new occupant
    in the same slot must not contribute to any previous return.
    """
    if rewards.shape != values.shape or rewards.shape[0] < 1:
        raise ValueError("Rewards and values need matching nonempty trajectories")
    if continues is not None and continues.shape != rewards.shape:
        raise ValueError("Continuity flags have to match rewards")
    future = torch.zeros_like(rewards[0]) if bootstrap is None else bootstrap
    follow = torch.zeros_like(future)
    advantage = []
    for i in range(len(rewards) - 1, -1, -1):
        discount = gamma if continues is None else gamma * continues[i]
        delta = rewards[i] + discount * future - values[i]
        follow = delta + discount * trace * follow
        advantage.append(follow)
        future = values[i]
    a = torch.stack(advantage[::-1])
    return a, a + values


def actor_critic(
    log_prob,
    values,
    rewards,
    entropy,
    *,
    entropy_weight=0.012,
    value_weight=0.25,
    active: Tensor | None = None,
    **kwargs,
):
    """Average over acting bodies. Life boundaries are supplied via continues."""
    if active is not None and (
        active.shape != rewards.shape or active.dtype != torch.bool
    ):
        raise ValueError("Supply one boolean activity flag per decision")

    def average(x):
        if active is None:
            return x.mean()
        return torch.where(active, x, 0).sum() / active.sum().clamp_min(1)

    advantage, target = advantages(rewards, values, **kwargs)
    policy = -average(log_prob * advantage)
    critic = average((values - target).square())
    mean_entropy = average(entropy)
    loss = policy + value_weight * critic - entropy_weight * mean_entropy
    return loss, {
        "policy": policy.detach(),
        "critic": critic.detach(),
        "entropy": mean_entropy.detach(),
    }
