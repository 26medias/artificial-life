"""Engine-equivalent one-subject rollout with differentiable private state."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from alife.core import Channels, Layout, RandomStream
from alife.habitats.encounters import FieldOfView, Motor, Passage, advance, plan, start

from .optimization import TrajectoryOptimizer
from .returns import actor_critic


@dataclass(frozen=True)
class Stimuli:
    fields: Channels

    @property
    def layout(self):
        b = self.fields["plan.origin"]
        return Layout(*b.shape[:2], b.device, b.dtype)

    def copy_(self, other):
        for k, value in self.fields.items():
            value.copy_(other.fields[k])

    def to(self, device):
        return Stimuli({k: v.to(device) for k, v in self.fields.items()})


def batch(cfg, layout, seed, index):
    rng = RandomStream(seed, layout.device, "encounter", str(index))
    data = Stimuli(plan(cfg, layout, rng.fork("surfaces")))
    draws = rng.fork("motion").uniform(cfg.steps, *layout.shape, dtype=layout.dtype)
    return data, draws


@dataclass(frozen=True)
class Trajectory:
    rewards: Tensor
    contacts: Tensor
    effort: Tensor
    actions: Tensor
    signals: Channels
    body: Channels
    memory: Channels


class Course:
    """Physical dynamics stay outside the gradient path.

    There is no differentiable shortcut from the hidden sign of a surface to a
    motor. The same body, sensors and contact calculation run inside the engine.
    """

    def __init__(self, cfg: Passage, device, *, sensor=FieldOfView):
        self.cfg = cfg
        self.body = Motor(cfg).to(device)
        self.eye = sensor(cfg).to(device)

    def initial(self, data):
        fields = start(self.cfg, data.fields)
        placement = {"position": fields["plan.origin"]}
        body = self.body.develop(data.layout, placement, {}, None)
        return fields, body

    def advance(self, fields, body, actions, t):
        intent = self.body(body, actions, {}, None)
        return advance(self.cfg, fields, body, intent, t)

    def observe(self, fields, body, tick):
        return self.eye.observe(fields, body)

    def run(self, brain, data, draws=None, *, intervention="intact", diagnostics=False):
        cfg = self.cfg
        fields, body = self.initial(data)
        memory = brain.initial(data.layout, {})
        scores, effects, effort, choices = [], [], [], []
        history = []
        names = ["entropy", "value", "log_prob", "reconstruction"]
        if brain.spec.modular:
            names.extend(["updated", "secretion", "levels"])
        for i in range(cfg.steps):
            obs = self.observe(fields, body, i)
            response = brain.step(
                obs,
                memory,
                {},
                draw=None if draws is None else draws[i],
                intervention=intervention(i)
                if callable(intervention)
                else intervention,
            )
            fields, body, events = self.advance(fields, body, response.actions, i)
            memory = response.memory
            scores.append(events["net"])
            effects.append(events["touch"])
            effort.append(events["effort"])
            choices.append(response.actions["motor"])
            history.append(
                response.signals
                if diagnostics
                else {k: response.signals[k] for k in names}
            )
        return Trajectory(
            torch.stack(scores),
            torch.stack(effects),
            torch.stack(effort),
            torch.stack(choices),
            {k: torch.stack([s[k] for s in history]) for k in history[0]},
            body,
            memory,
        )


def objective(trajectory, *, anchor=0.0, reconstruct=0.025):
    signals = trajectory.signals
    loss, stats = actor_critic(
        signals["log_prob"],
        signals["value"],
        trajectory.rewards,
        signals["entropy"],
        gamma=0.97,
        trace=0.90,
        entropy_weight=0.002,
    )
    error = signals["reconstruction"].mean()
    loss = loss + reconstruct * error
    events = trajectory.contacts
    if anchor:
        if "secretion" not in signals:
            raise ValueError("A recurrent reference has no secretion labels")
        # Each two-tick update can reflect contacts in those completed ticks.
        target = torch.maximum(events[1:-1], events[:-2]).clamp_max(1)
        updated = signals["updated"][2:]
        costs = (target - signals["secretion"][2:, ..., :2]).square().mean(-1)
        weights = updated * (1 + 3 * target.amax(-1))
        grounding = (costs * weights).sum() / weights.sum().clamp_min(1)
        loss = loss + anchor * grounding
        stats["grounding"] = grounding.detach()
    stats.update(
        {
            "net": trajectory.rewards.sum(0).mean(),
            "gain": events[..., 0].sum(0).mean(),
            "harm": events[..., 1].sum(0).mean(),
            "effort": trajectory.effort.mean(),
            "reconstruction": error.detach(),
        }
    )
    return loss, stats


class NavigatorTrainer(TrajectoryOptimizer):
    def __init__(self, brain, config, course, *, anchor=0.0, graph=False):
        super().__init__(brain, config, graph=graph)
        self.course = course
        self.anchor = anchor

    def backward(self, schedule, draws):
        run = self.course.run(self.brain, schedule, draws)
        loss, stats = objective(
            run, anchor=self.anchor, reconstruct=self.config.reconstruct
        )
        loss.backward()
        return stats
