"""Time-major rollout for the exogenous sampling assay."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from alife.habitats.sampling import Schedule, benefit, sample
from alife.neural.sites import SiteBrain

from .returns import actor_critic


@dataclass(frozen=True)
class Responses:
    rewards: Tensor
    actions: Tensor
    effects: Tensor
    signals: dict[str, Tensor]


def rollout(
    brain: SiteBrain,
    schedule: Schedule,
    draws: Tensor | None = None,
    *,
    intervention="intact",
    genes=None,
    diagnostics=False,
) -> Responses:
    layout = schedule.layout
    genes = {} if genes is None else genes
    state = brain.initial(layout, genes)
    feedback = layout.zeros(2)
    control = "intact" if intervention == "shuffled" else intervention
    keys = ["log_prob", "entropy", "value", "forecast"]
    if brain.spec.modular:
        keys.extend(["updated", "secretion"])
    history, actions, effects = [], [], []
    if intervention == "shuffled" and layout.worlds == 1:
        raise ValueError("Shuffled feedback needs multiple worlds")
    for i in range(len(schedule.sites)):
        observations = {"sites": schedule.sites[i], "feedback": feedback}
        decision = brain.step(
            observations,
            state,
            genes,
            draw=None if draws is None else draws[i],
            intervention=control,
        )
        chosen = decision.actions["site"]
        effect = sample(schedule.effects[i], chosen)
        feedback = effect.roll(1, 0) if intervention == "shuffled" else effect
        state = decision.memory
        history.append(
            decision.signals if diagnostics else {k: decision.signals[k] for k in keys}
        )
        actions.append(chosen)
        effects.append(effect)
    actual = torch.stack(effects)
    return Responses(
        benefit(actual),
        torch.stack(actions),
        actual,
        {k: torch.stack([step[k] for step in history]) for k in history[0]},
    )


def objective(brain, schedule, draws, *, anchor=0.0, prediction=0.4):
    trajectory = rollout(brain, schedule, draws)
    signals = trajectory.signals
    loss, log = actor_critic(
        signals["log_prob"], signals["value"], trajectory.rewards, signals["entropy"]
    )
    error = (signals["forecast"] - trajectory.effects).square().mean()
    loss = loss + prediction * error
    log.update({"forecast": error.detach(), "net": trajectory.rewards.mean()})
    if anchor:
        if not brain.spec.modular:
            raise ValueError("A secretion anchor requires the regulator")
        # Only the current sensed effects can label secretion. At t=0 the
        # organism has no past sample. Held drive does not incur a new loss.
        direct = signals["secretion"][1:, ..., :2]
        mask = signals["updated"][1:]
        costs = (direct - trajectory.effects[:-1]).square().mean(-1)
        grounding = (costs * mask).sum() / mask.sum().clamp_min(1)
        loss = loss + anchor * grounding
        log["anchor"] = grounding.detach()
    return loss, log
