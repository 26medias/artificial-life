"""On-policy learning from individual lives in a changing population."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from alife.core import Channels, Engine, State
from alife.learning.optimization import TrajectoryOptimizer
from alife.learning.returns import actor_critic
from alife.learning.windows import DrawTable


@dataclass
class Lives:
    """All leading axes are time, independent world and physical slot.

    A recycled slot can contain multiple individuals. Only equal, nonnegative
    IDs in successive rows represent a continuing life.
    """

    uid: Tensor
    died: Tensor
    reproduced: Tensor
    newborn: Tensor
    signals: Channels
    events: Channels
    final: State
    group: str

    @property
    def active(self):
        return self.uid >= 0

    @property
    def continues(self):
        last = self.final.groups[self.group].uid.unsqueeze(0)
        following = torch.cat((self.uid[1:], last), 0)
        return self.active & (self.uid == following)

    def loss(self, rewards, **kwargs):
        """Per-decision policy gradient. Rewards do not propagate through physics."""
        if rewards.shape != self.uid.shape:
            raise ValueError("Expected one individual reward for each time and slot")
        return actor_critic(
            self.signals["log_prob"],
            self.signals["value"],
            rewards.detach(),
            self.signals["entropy"],
            active=self.active,
            continues=self.continues,
            **kwargs,
        )


def collect(
    engine: Engine,
    state: State,
    group: str,
    steps: int,
    *,
    draws: DrawTable | None = None,
    signals=(),
    events=(),
):
    """Run the real engine and keep only the required learning channels.

    An omitted table uses the same draws as public inference and checkpoints.
    The caller chooses how this body's experienced events give a reward.
    """
    if (
        group not in state.groups
        or steps < 1
        or (draws is not None and draws.steps != steps)
    ):
        raise ValueError("Use an existing group and matching positive window lengths")
    readings = {k: [] for k in ("log_prob", "entropy", "value", *signals)}
    outcomes = {k: [] for k in events}
    lifecycle = {k: [] for k in ("uid", "died", "reproduced", "newborn")}
    for t in range(steps):
        step = engine(state) if draws is None else engine(state, stream=draws.at(t))
        record = step.records[group]
        for k, items in lifecycle.items():
            items.append(getattr(record, k))
        for k, items in readings.items():
            items.append(record.signals[k])
        for k, items in outcomes.items():
            items.append(record.events[k].detach())
        state = step.state

    def stack(values):
        return {k: torch.stack(items) for k, items in values.items()}

    return Lives(
        **stack(lifecycle),
        signals=stack(readings),
        events=stack(outcomes),
        final=state,
        group=group,
    )


class PopulationTrainer(TrajectoryOptimizer):
    """Learn a shared controller from the experience of its separate bodies."""

    def __init__(
        self, engine, group, config, objective, *, signals=(), events=(), graph=False
    ):
        super().__init__(engine.groups[group].controller, config, graph=graph)
        self.engine = engine
        self.group = group
        self.objective = objective
        self.signals = tuple(signals)
        self.events = tuple(events)

    def backward(self, schedule, draws):
        lives = collect(
            self.engine,
            schedule.state,
            self.group,
            draws.steps,
            draws=draws,
            signals=self.signals,
            events=self.events,
        )
        loss, stats = self.objective(lives)
        loss.backward()
        return stats
