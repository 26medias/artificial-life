"""Sample shared physical trajectories while differentiating private learning."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.core import RandomStream, State
from alife.experiments.credit import DEFAULT_FIELD, GROUP, experiment
from alife.learning.optimization import TrajectoryOptimizer
from alife.learning.returns import actor_critic


@dataclass(frozen=True)
class Founders:
    """New initial body and habitat tensors for a fixed training graph."""

    state: State

    def copy_(self, source):
        if self.state.worlds != source.state.worlds:
            raise ValueError("The number of worlds must stay fixed during replay")
        # These trials use the same shape, founder age, identity and zero
        # memory throughout. All stochastic choices are on the draw tape.
        for left, right in (
            (self.state.fields, source.state.fields),
            (self.state.groups[GROUP].body, source.state.groups[GROUP].body),
        ):
            if left.keys() != right.keys():
                raise ValueError("Fields and bodies differ")
            for k, dest in left.items():
                if dest.shape != right[k].shape:
                    raise ValueError("Input shape mismatch")
                dest.copy_(right[k])
        return self


@dataclass(frozen=True)
class History:
    state: State
    net: torch.Tensor
    signals: dict
    actions: dict
    events: dict


def stacked(records):
    return (
        {k: torch.stack([row[k] for row in records]) for k in records[0]}
        if records
        else {}
    )


class Course:
    """A fully funded cohort with several bodies and no demographic events.

    The physical components are shared with Engine, including optical
    occlusion, simultaneous resource allocation and pairwise transfers.
    All individuals remain alive, so no slot allocation or masking is needed.
    Draws are explicit and all physics runs outside the neural gradient.
    """

    def __init__(self, brain, device, *, cfg=DEFAULT_FIELD, slots=6, inertia=0.0):
        self.cfg = cfg
        self.slots = slots
        self.sim = experiment(brain, cfg=cfg, slots=slots, inertia=inertia).to(device)
        self.spec = self.sim.groups[GROUP]

    @torch.no_grad()
    def batch(self, worlds, steps, seed, index=0):
        c = self.cfg
        if (
            steps < 1
            or steps >= c.lifetime
            or steps * (c.flux * self.slots + c.basal + c.work + c.cost) >= c.initial
            or steps * (c.flux * self.slots * c.efficiency + c.aperture)
            >= c.limit - c.initial
        ):
            raise ValueError("Use a funded course without deaths or reserve clipping")
        if not 0 <= index < 1_000_000:
            raise ValueError("Invalid trajectory index")
        life = self.sim.start(worlds, seed=seed * 1_000_000 + index)
        rng = RandomStream(seed, life.device, "credit", str(index))
        choices = rng.uniform(steps, 2, worlds, self.slots)
        if self.spec.controller.stochastic:
            release = rng.fork("release").uniform(
                steps, self.spec.controller.draws, worlds, self.slots
            )
            choices = torch.cat((choices, release), 1)
        return Founders(life), choices

    @torch.no_grad()
    def advance(self, state, actions):
        p = state.groups[GROUP]
        commands = self.spec.body(p.body, actions, p.genes, None)
        outcome = self.sim.habitat(state, {GROUP: commands}, None)
        row = outcome.groups[GROUP]
        e = row.events
        net = e["food"] + e["earned"] - e["spent"] - e["paid"]
        return row.body, outcome.fields, e, net

    def run(
        self,
        brain,
        life,
        draws,
        *,
        training=False,
        block=None,
        override=None,
        override_mask=None,
        details=False,
        truncate=0,
        first_order=False,
    ):
        state = life.state
        shape = state.groups[GROUP].uid.shape
        count = 2 + brain.draws
        if draws.ndim != 4 or not len(draws) or draws.shape[1:] != (count, *shape):
            raise ValueError(
                "Supply command draws and any stochastic gain draws per step"
            )
        if override is not None and override.shape != (len(draws), *shape, 2):
            raise ValueError("Supply two gains per body per step")
        net, signals, actions, events = [], [], [], []
        for i, x in enumerate(draws.unbind(0)):
            p = state.groups[GROUP]
            if truncate and i and i % truncate == 0:
                # Truncate the outer gradient, never the private experience.
                p = replace(p, memory={k: v.detach() for k, v in p.memory.items()})
            elif first_order:
                # Approximate the meta-gradient by treating the sampled
                # policy score as a constant. Keep gradients through all
                # previous gains, weights, normalization and signal dynamics.
                p = replace(
                    p,
                    memory={
                        **p.memory,
                        "actor_trace": p.memory["actor_trace"].detach(),
                    },
                )
            obs = self.spec.sensor(state, GROUP, None)
            draw = dict(zip(brain.policy.widths, x[:2].unbind(0), strict=True))
            choice = brain.step(
                obs,
                p.memory,
                draw,
                training=training,
                release=(x[2] if brain.budgeted else x[2:].movedim(0, -1))
                if brain.stochastic
                else None,
                block=block,
                override=override[i] if override is not None else None,
                override_mask=override_mask,
            )
            body, fields, e, change = self.advance(state, choice.actions)
            pop = replace(p, age=p.age + 1, body=body, memory=choice.memory)
            state = State(state.seed, state.tick + 1, fields, {GROUP: pop})
            net.append(change)
            if details:
                actions.append(choice.actions)
                events.append(e)
            keys = (
                (
                    "gain",
                    "proposed",
                    "log_prob",
                    "baseline",
                    "entropy",
                    "reconstruction",
                )
                if training
                else ("gain",)
            )
            signals.append(
                {**choice.signals, "opening": p.body["energy"]}
                if details
                else {k: choice.signals[k] for k in keys}
            )
        return History(
            state, torch.stack(net), stacked(signals), stacked(actions), stacked(events)
        )


class Trainer(TrajectoryOptimizer):
    """Shared parameters, with each body's score weighted by its own return."""

    def __init__(self, brain, config, course, *, graph=False):
        super().__init__(brain, config, graph=graph)
        self.course = course

    def backward(self, schedule, draws):
        result = self.course.run(
            self.brain,
            schedule,
            draws,
            training=True,
            truncate=self.config.truncate,
            first_order=self.config.first_order,
        )
        s = result.signals
        loss, stats = actor_critic(
            s["log_prob"],
            s["baseline"],
            result.net / self.brain.scale,
            s["entropy"],
            gamma=0.98,
            trace=0.93,
            entropy_weight=0.0,
        )
        error = s["reconstruction"].mean()
        objective = loss + self.config.reconstruct * error
        objective.backward()
        gain = s["proposed"].detach()
        stats.update(
            net=result.net.mean(),
            late=result.net[-len(result.net) // 4 :].mean(),
            motor=gain[..., 0].mean(),
            pump=gain[..., 1].mean(),
            spread=gain.std(0).mean(),
            reconstruction=error.detach(),
        )
        return stats
