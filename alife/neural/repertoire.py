"""Let one body learn how often to use each of several inherited motors."""

from __future__ import annotations

import math

import torch
from torch import nn

from alife.core import Controller, Decision, Genome, select
from alife.neural.reinforcement import PrivateActorCritic, TraceRates


def choose(genes, index):
    """Pick one inherited parameter set per individual, preserving other axes."""
    result = {}
    for name, x in genes.items():
        ids = index.reshape(*index.shape, *([1] * (x.ndim - 2)))
        ids = ids.expand(*index.shape, 1, *x.shape[3:])
        result[name] = x.gather(2, ids).squeeze(2)
    return result


def separate(genes):
    """Keep shared selector parameters out of a bank of option-specific motors."""
    bank, shared = {}, {}
    for k, x in genes.items():
        if k.startswith("selector."):
            shared[k.removeprefix("selector.")] = x
        else:
            bank[k] = x
    return bank, shared


class RepertoireGenome(Genome):
    """Copy the full motor bank intact and apply a selector's inheritance law."""

    def __init__(self, motors, selector):
        super().__init__()
        self.motors = motors
        self.selector = selector

    @staticmethod
    def combine(bank, shared):
        if not bank or not shared or any(k.startswith("selector.") for k in bank):
            raise ValueError("Use separate motor and selector genes")
        return {**bank, **{"selector." + k: v for k, v in shared.items()}}

    def founders(self, layout, rng):
        return self.combine(
            self.motors.founders(layout, rng.fork("motors")),
            self.selector.founders(layout, rng.fork("selector")),
        )

    def inherit(self, parents, rng):
        bank, shared = separate(parents)
        return self.combine(bank, self.selector.inherit(shared, rng.fork("selector")))


class Hold(nn.Module):
    """Experimental intervention on the executed option, after updating activity."""

    def __init__(self, rule, option):
        super().__init__()
        self.rule = rule
        self.gene_shapes = getattr(rule, "gene_shapes", {})
        self.register_buffer("option", option)

    def initial(self, layout, options):
        return self.rule.initial(layout, options)

    def forward(self, memory, payoff, draw, *genes):
        _, updated, signals = self.rule(memory, payoff, draw, *genes)
        if self.option.shape != draw.shape or self.option.dtype != torch.long:
            raise ValueError("Use one forced index per body")
        return self.option, updated, signals


class ReinforcedChoice(nn.Module):
    """Unconditional private preference updated by a constant-feature critic."""

    def __init__(self, options, rates, learn):
        super().__init__()
        self.learn = learn
        self.learner = PrivateActorCritic(options, 1, rates)
        self.register_buffer("codes", torch.eye(options))

    def initial(self, layout, options):
        if options != len(self.codes):
            raise ValueError("Incompatible number of options")
        return self.learner.initial(layout)

    def forward(self, memory, payoff, draw):
        candidate, updated, info = self.learner(
            memory,
            self.codes.expand(*payoff.shape, -1, -1),
            torch.ones_like(payoff)[..., None],
            payoff,
            draw,
            learn=self.learn,
        )
        return candidate, updated, {"error": info["error"]}


def initial_choices(selector, layout, options):
    """Start a private selector with no preceding choice or accumulated payoff."""
    private = selector.initial(layout, options)
    if (
        private.keys() & {"index", "phase", "total"}
        or "actor" not in private
        or "experienced" not in private
        or private["actor"].shape != (*layout.shape, options)
        or private["experienced"].shape != layout.shape
        or private["experienced"].dtype != torch.bool
    ):
        raise ValueError("Incompatible private selector state")
    return {
        **private,
        "phase": layout.zeros(dtype=torch.long),
        "index": layout.zeros(dtype=torch.long),
        "total": layout.zeros(),
    }


def choose_for_duration(
    selector, memory, reading, rng, *, duration, unit=1.0, shared=None
):
    """Credit the preceding bout and hold the chosen option between updates."""
    if (
        type(duration) is not int
        or duration < 1
        or not math.isfinite(unit)
        or unit <= 0
    ):
        raise ValueError("Expected a positive bout length and feedback scale")
    if reading.shape != memory["total"].shape or not reading.is_floating_point():
        raise ValueError("Use one feedback reading per slot")
    boundary = memory["phase"] == 0
    # A newborn has no previous command, even if its first reading is nonzero.
    total = memory["total"] + reading
    payoff = select(boundary & memory["experienced"], total / (unit * duration))
    draw = rng.fork("selection").uniform(*reading.shape, dtype=reading.dtype)
    private = {k: v for k, v in memory.items() if k not in ("phase", "total")}
    if shared is not None:
        candidate, updated, info = selector(private, payoff, draw, shared)
    else:
        candidate, updated, info = selector(private, payoff, draw)
    if updated.keys() != private.keys() - {"index"}:
        raise ValueError("Selector changed its private channels")
    index = select(boundary, candidate, memory["index"])
    state = {
        **{k: select(boundary, x, memory[k]) for k, x in updated.items()},
        "index": index,
        "phase": (memory["phase"] + 1).remainder(duration),
        "total": select(~boundary, total),
    }
    return state, {
        **{k: select(boundary, v) for k, v in info.items()},
        "boundary": boundary,
        "index": index,
        "probability": state["actor"].softmax(-1),
        "payoff": payoff,
    }


class Repertoire(Controller):
    """Learn private preferences at a slower rate than sensorimotor control.

    Motor tensors have shape [world, slot, option, ...]. An existing
    stateless motor maps the current scene and the chosen parameters to
    actions on *every* tick. Only the parameter index is held. The selector
    gets one scalar from the body after each movement. It credits the mean
    over a completed bout to the previous index, in units set by the caller.

    The default selector learns a private unconditional preference. A custom
    selector initializes from (layout, options). It receives its private
    memory with the previous index, feedback and a uniform draw. Return
    (index, updated, diagnostics), including logits under "actor" and a mask
    for the previous decision under "experienced" in the updated memory.
    A selector has no view of the motor weights or other options' outcomes.

    Selectors declaring gene_shapes receive those channels as a fourth
    argument. RepertoireGenome stores them once per body under "selector.".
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
        selector=None,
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
        if selector is None:
            selector = ReinforcedChoice(
                options, rates if rates is not None else TraceRates(), learn
            )
        elif rates is not None or not learn:
            raise ValueError("Set learning options on the custom selector")
        self.selector = selector
        self.gene_shapes = getattr(selector, "gene_shapes", {})

    def initial(self, layout, genes):
        if self.gene_shapes:
            genes, shared = separate(genes)
            if shared.keys() != self.gene_shapes.keys() or any(
                x.shape != (*layout.shape, *self.gene_shapes[k])
                for k, x in shared.items()
            ):
                raise ValueError("Incompatible selector genes")
        if not genes or any(
            x.shape[:3] != (*layout.shape, self.options) for x in genes.values()
        ):
            raise ValueError("Every inherited tensor needs a full option axis")
        index = layout.zeros(dtype=torch.long)
        if self.motor.initial(layout, choose(genes, index)):
            raise ValueError("The motor must have no private state")
        return initial_choices(self.selector, layout, self.options)

    def forward(self, observations, memory, genes, rng):
        reading = observations[self.feedback]
        shared = None
        if self.gene_shapes:
            genes, shared = separate(genes)
        state, signals = choose_for_duration(
            self.selector,
            memory,
            reading,
            rng,
            duration=self.duration,
            unit=self.unit,
            shared=shared,
        )
        index = state["index"]
        scene = {k: v for k, v in observations.items() if k != self.feedback}
        decision = self.motor(scene, {}, choose(genes, index), rng.fork("motor"))
        if decision.memory:
            raise ValueError("The motor must have no private state")
        return Decision(
            decision.actions,
            state,
            signals={
                **signals,
                **{"motor." + k: v for k, v in decision.signals.items()},
            },
        )
