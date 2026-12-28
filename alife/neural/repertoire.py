"""Let one body learn how often to use each of several inherited motors."""

from __future__ import annotations

import math

import torch

from alife.core import Controller, Decision, select
from alife.neural.reinforcement import PrivateActorCritic, TraceRates


def choose(genes, index):
    """Pick one inherited parameter set per individual, preserving other axes."""
    result = {}
    for name, x in genes.items():
        ids = index.reshape(*index.shape, *([1] * (x.ndim - 2)))
        ids = ids.expand(*index.shape, 1, *x.shape[3:])
        result[name] = x.gather(2, ids).squeeze(2)
    return result


class Repertoire(Controller):
    """Learn private preferences at a slower rate than sensorimotor control.

    Every inherited tensor has shape [world, slot, option, ...]. An existing
    stateless motor maps the current scene and the chosen parameters to
    actions on *every* tick. Only the parameter index is held. The selector
    gets one scalar from the body after each movement. It credits the mean
    over a completed bout to the previous index, in units set by the caller.

    The private critic has a constant feature. This learns an unconditional
    preference that can change with experience. There is no task context,
    external synchronization signal or observation of the other outcomes.
    """

    def __init__(
        self,
        motor,
        options,
        feedback,
        *,
        duration=1,
        unit=1.0,
        rates=None,
        learn=True,
    ):
        super().__init__()
        if (
            type(options) is not int
            or options < 2
            or type(duration) is not int
            or duration < 1
            or not isinstance(feedback, str)
            or not feedback
            or not math.isfinite(unit)
            or unit <= 0
        ):
            raise ValueError(
                "Choose at least two options, a scalar channel and positive duration and scale"
            )
        self.motor = motor
        self.options = options
        self.duration = duration
        self.unit = unit
        self.feedback = feedback
        self.learn = learn
        self.selector = PrivateActorCritic(
            options, 1, rates if rates is not None else TraceRates()
        )
        self.register_buffer("codes", torch.eye(options))

    def initial(self, layout, genes):
        if not genes or any(
            x.shape[:3] != (*layout.shape, self.options) for x in genes.values()
        ):
            raise ValueError("Every inherited tensor needs a full option axis")
        index = layout.zeros(dtype=torch.long)
        if self.motor.initial(layout, choose(genes, index)):
            raise ValueError("The motor must have no private state")
        return {
            **self.selector.initial(layout),
            "phase": layout.zeros(dtype=torch.long),
            "index": index,
            "total": layout.zeros(),
        }

    def forward(self, observations, memory, genes, rng):
        reading = observations[self.feedback]
        if reading.shape != memory["total"].shape or not reading.is_floating_point():
            raise ValueError("Use one feedback reading per slot")
        boundary = memory["phase"] == 0
        # A newborn has no previous command, even if its first reading is nonzero.
        total = memory["total"] + reading
        payoff = select(
            boundary & memory["experienced"], total / (self.unit * self.duration)
        )
        draw = rng.fork("selection").uniform(*reading.shape, dtype=reading.dtype)
        candidate, updated, info = self.selector(
            memory,
            self.codes.expand(*reading.shape, -1, -1),
            torch.ones_like(reading)[..., None],
            payoff,
            draw,
            learn=self.learn,
        )
        index = select(boundary, candidate, memory["index"])
        state = {
            **{k: select(boundary, x, memory[k]) for k, x in updated.items()},
            "index": index,
            "phase": (memory["phase"] + 1).remainder(self.duration),
            "total": select(~boundary, total),
        }
        scene = {k: v for k, v in observations.items() if k != self.feedback}
        decision = self.motor(scene, {}, choose(genes, index), rng.fork("motor"))
        if decision.memory:
            raise ValueError("The motor must have no private state")
        return Decision(
            decision.actions,
            state,
            signals={
                **{"motor." + k: v for k, v in decision.signals.items()},
                "boundary": boundary,
                "index": index,
                "probability": state["actor"].softmax(-1),
                "payoff": payoff,
                "error": select(boundary, info["error"]),
            },
        )
