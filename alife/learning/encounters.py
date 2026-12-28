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


def batch(cfg, layout, seed, index, *, spectra=None):
    rng = RandomStream(seed, layout.device, "encounter", str(index))
    data = Stimuli(plan(cfg, layout, rng.fork("surfaces"), spectra=spectra))
    draws = rng.fork("motion").uniform(cfg.steps, *layout.shape, dtype=layout.dtype)
    return data, draws


@dataclass(frozen=True)
class Checkpoint:
    """A decision boundary with no pending action. Treat the tensors as read-only."""

    tick: int
    fields: Channels
    body: Channels
    memory: Channels


@dataclass(frozen=True)
class Trajectory:
    rewards: Tensor
    contacts: Tensor
    effort: Tensor
    actions: Tensor
    signals: Channels
    body: Channels
    memory: Channels

    def followed_by(self, other):
        """Concatenate two consecutive runs and retain the final private state."""
        if self.signals.keys() != other.signals.keys():
            raise ValueError("Both segments must record the same signals")
        return Trajectory(
            torch.cat((self.rewards, other.rewards)),
            torch.cat((self.contacts, other.contacts)),
            torch.cat((self.effort, other.effort)),
            torch.cat((self.actions, other.actions)),
            {k: torch.cat((v, other.signals[k])) for k, v in self.signals.items()},
            other.body,
            other.memory,
        )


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

    def begin(self, brain, data):
        fields, body = self.initial(data)
        return Checkpoint(0, fields, body, brain.initial(data.layout, {}))

    def run(self, brain, data, draws=None, *, intervention="intact", diagnostics=False):
        run, _ = self.segment(
            brain,
            self.begin(brain, data),
            self.cfg.steps,
            draws,
            intervention=intervention,
            diagnostics=diagnostics,
        )
        return run

    def segment(
        self,
        brain,
        start,
        stop,
        draws=None,
        *,
        intervention="intact",
        diagnostics=False,
        observe=None,
    ):
        """Run [start.tick, stop) with the original draw schedule.

        An optional observer receives local readings and the pre-decision
        memory. Its output has no path into the controller. Never mutate
        the inputs in place, including when recording observations.
        """
        if not 0 <= start.tick < stop <= self.cfg.steps:
            raise ValueError("Choose a nonempty interval within this encounter")
        if draws is not None and len(draws) < stop:
            raise ValueError("Use a draw schedule indexed from the start of life")
        fields, body, memory = start.fields, start.body, start.memory
        scores, effects, effort, choices = [], [], [], []
        history = []
        names = ["entropy", "value", "log_prob", "reconstruction"]
        if brain.spec.modular:
            names.extend(["updated", "secretion", "levels"])
        for i in range(start.tick, stop):
            obs = self.observe(fields, body, i)
            if observe is not None:
                observe(i, obs, memory)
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
        run = Trajectory(
            torch.stack(scores),
            torch.stack(effects),
            torch.stack(effort),
            torch.stack(choices),
            {k: torch.stack([s[k] for s in history]) for k in history[0]},
            body,
            memory,
        )
        return run, Checkpoint(stop, fields, body, memory)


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
