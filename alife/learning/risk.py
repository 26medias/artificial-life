"""Batched contact and survival trajectories with private, differentiable regulation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import Channels, RandomStream
from alife.habitats import risk
from alife.learning.encounters import Stimuli
from alife.learning.optimization import TrajectoryOptimizer
from alife.learning.returns import actor_critic


def batch(cfg, law, layout, seed, index):
    rng = RandomStream(seed, layout.device, "risk", str(index))
    data = Stimuli(risk.plan(cfg, law, layout, rng.fork("habitat")))
    draws = rng.fork("choices").uniform(cfg.steps, *layout.shape, dtype=layout.dtype)
    return data, draws


@dataclass(frozen=True)
class Boundary:
    tick: int
    fields: Channels
    body: Channels
    memory: Channels
    alive: torch.Tensor


class Course:
    """One subject per world. Empty rows never become active again."""

    def __init__(self, cfg, law, device="cpu"):
        self.cfg, self.law = cfg, law
        self.body = risk.Body(cfg).to(device)
        self.eye = risk.Eye(cfg, law).to(device)

    def begin(self, brain, data):
        layout = data.layout
        body = self.body.develop(layout, risk.placement(data.fields), {}, None)
        return Boundary(
            0,
            risk.e.start(self.cfg, data.fields),
            body,
            brain.initial(layout, {}),
            layout.founders(),
        )

    def step(
        self,
        brain,
        state,
        *,
        draw=None,
        forced=None,
        intervention="intact",
        levels=None,
    ):
        obs = self.eye.observe(state.fields, state.body)
        decision = brain.step(
            obs,
            state.memory,
            draw=draw,
            forced=forced,
            intervention=intervention,
            levels=levels,
        )
        intent = self.body(state.body, decision.actions, {}, None)
        fields, body, alive, event = risk.advance(
            self.cfg,
            self.law,
            state.fields,
            state.body,
            state.alive,
            intent,
            state.tick,
        )
        return (
            Boundary(state.tick + 1, fields, body, decision.memory, alive),
            decision,
            event,
        )

    def segment(
        self,
        brain,
        state,
        steps,
        *,
        draws=None,
        forced=None,
        intervention="intact",
        diagnostics=False,
    ):
        expected = (steps, *state.alive.shape)
        if not 0 < steps <= self.cfg.steps - state.tick or any(
            x is not None and x.shape != expected for x in (draws, forced)
        ):
            raise ValueError(
                "Supply a valid segment with one draw or action per step and body"
            )
        frames = []
        for i in range(steps):
            active = state.alive
            state, decision, events = self.step(
                brain,
                state,
                draw=None if draws is None else draws[i],
                forced=None if forced is None else forced[i],
                intervention=intervention,
            )
            data = {
                "active": active,
                "alive": state.alive,
                "food": events["food"],
                "damage": events["damage"],
                **{k: decision.signals[k] for k in ("log_prob", "entropy", "value")},
            }
            if diagnostics:
                data.update(
                    motor=decision.actions["motor"],
                    reserves=events["after"],
                    levels=decision.signals["levels"],
                    drive=decision.signals["drive"],
                    position=state.body["position"],
                )
            frames.append(data)
        return state, {k: torch.stack([x[k] for x in frames]) for k in frames[0]}


def objective(history, law, fit):
    active, alive = history["active"], history["alive"]
    loss, stats = actor_critic(
        history["log_prob"],
        history["value"],
        alive.float() * 0.1,
        history["entropy"],
        continues=alive,
        active=active,
        gamma=fit.gamma,
        trace=fit.trace,
        entropy_weight=fit.entropy,
    )
    stats.update(
        lifetime=alive.float().sum(0).mean(),
        survived=alive[-1].float().mean(),
        meals=history["food"].sum(0).mean() / law.food,
        injuries=history["damage"].sum(0).mean() / law.damage,
    )
    return loss, stats


class Trainer(TrajectoryOptimizer):
    def __init__(self, brain, fit, course, *, graph=False):
        super().__init__(brain, fit, graph=graph)
        self.course = course

    def backward(self, schedule, draws):
        state = self.course.begin(self.brain, schedule)
        _, history = self.course.segment(
            self.brain, state, self.course.cfg.steps, draws=draws
        )
        loss, stats = objective(history, self.course.law, self.config)
        loss.backward()
        return stats
