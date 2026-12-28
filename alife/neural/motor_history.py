"""Adapt a categorical policy from private efference copies and measured changes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from alife.core import Controller, Decision


@dataclass(frozen=True)
class HistoryRule:
    depth: int = 3
    step: float = 0.8
    baseline: float = 0.1
    bound: float = 8.0

    def __post_init__(self):
        if (
            type(self.depth) is not int
            or self.depth < 1
            or not all(math.isfinite(x) for x in (self.step, self.baseline, self.bound))
            or self.step < 0
            or not 0 <= self.baseline <= 1
            or self.bound <= 0
        ):
            raise ValueError("Invalid command history or learning coefficients")


class MotorHistory(nn.Module):
    """An immediate policy gradient using one coefficient per action lag.

    Use adapt before sampling and remember after sampling. Measurement is
    one private scalar per individual. The next reading updates the previous
    decision. All actions, including waiting, are treated alike. Logit offsets
    are independent of action labels and the number of available motors.
    """

    def __init__(self, rule=HistoryRule()):
        super().__init__()
        self.rule = rule

    def initial(self, layout):
        d = self.rule.depth
        return {
            "commands": layout.full(-1, d, dtype=torch.long),
            "sensitivity": layout.zeros(d),
            "score": layout.zeros(d),
            "earlier_score": layout.zeros(d),
            "measurement": layout.zeros(),
            "baseline": layout.zeros(),
        }

    def adapt(
        self, state, measurement, actions, *, gain=None, late=False, outflow=None
    ):
        old = state["commands"]
        if (
            measurement.shape != old.shape[:-1]
            or actions < 1
            or (gain is not None and gain.shape != measurement.shape)
            or (outflow is not None and outflow.shape != measurement.shape)
        ):
            raise ValueError("Expected a private scalar and a nonempty action space")
        valid = old[..., 0] >= 0
        # An optional measured outflow adjusts this update alone. Keep the
        # actual reading as the reference for the next choice.
        adjusted = measurement if outflow is None else measurement + outflow
        change = adjusted - state["measurement"]
        error = torch.where(valid, change - state["baseline"], 0.0)
        baseline = state["baseline"] + self.rule.baseline * error
        gradient = state["earlier_score" if late else "score"]
        scale = error if gain is None else error * gain
        weights = (
            state["sensitivity"] + (self.rule.step * scale).unsqueeze(-1) * gradient
        )
        weights = weights / (
            weights.norm(dim=-1, keepdim=True) / self.rule.bound
        ).clamp_min(1)
        commands = torch.arange(actions, device=old.device)
        features = (old.unsqueeze(-2) == commands[:, None]).to(weights.dtype)
        bias = (features * weights.unsqueeze(-2)).sum(-1)
        return (
            bias,
            features,
            {
                "sensitivity": weights,
                "baseline": baseline,
                "measurement": measurement,
                "earlier_score": state["score"],
            },
        )

    @staticmethod
    def remember(state, updated, features, probabilities, action):
        old = state["commands"]
        if (
            old.shape[:-1] != action.shape
            or action.dtype != torch.long
            or features.shape[:-1] != probabilities.shape
            or probabilities.shape[:-1] != action.shape
            or old.shape[-1] != features.shape[-1]
        ):
            raise ValueError("Incompatible action, history and proposal")
        chosen = (old == action.unsqueeze(-1)).to(probabilities.dtype)
        expected = (features * probabilities.unsqueeze(-1)).sum(-2)
        return {
            **updated,
            "commands": torch.cat((action.unsqueeze(-1), old[..., :-1]), -1),
            "score": chosen - expected,
        }


class InheritedMeasure(nn.Module):
    """Read a private scalar and optional one-step offset using fixed loci.

    Inputs are receptor readings converted to physical units. The offset
    contributes once, unlike the levels, whose changes drive reinforcement.
    Nothing here changes the input to the shared controller.
    """

    def __init__(self, levels, offset=None):
        super().__init__()
        self.levels = tuple(levels)
        self.offset = offset
        names = self.levels if offset is None else (*self.levels, offset)
        if not self.levels or not all(isinstance(k, str) and k for k in names):
            raise ValueError("Provide one gene name per internal channel")

    def forward(self, levels, exported, genes):
        weights = torch.stack([genes[k] for k in self.levels], -1)
        if weights.shape != levels.shape:
            raise ValueError("Each private level needs a scalar coefficient")
        reading = (levels * weights).sum(-1)
        if self.offset is None:
            return reading, None
        if exported is None or genes[self.offset].shape != reading.shape:
            raise ValueError("Expected measured outflow and a scalar offset gene")
        return reading, exported.sum(-1) * genes[self.offset]


class Practice(Controller):
    """Pair an intake controller with a private memory of outgoing commands.

    The shared policy receives the adjustment before choosing, so the stored
    embedding and the feedback at the next tick refer to the action taken.
    A signed linear combination of interoceptive readings supplies the
    measurement. No event or physical state outside the receptors is used.
    """

    def __init__(
        self,
        model,
        scale,
        rule=HistoryRule(),
        *,
        late=False,
        learn=True,
        gain_gene=None,
        outflow_key=None,
        measure=None,
        transition=None,
    ):
        super().__init__()
        scale = torch.as_tensor(scale, dtype=torch.float32)
        if (
            scale.shape != (model.internal,)
            or not model.internal
            or not scale.isfinite().all()
        ):
            raise ValueError("Supply a finite scale per internal receptor")
        self.model = model
        self.register_buffer("scale", scale.clone().detach())
        self.motor = MotorHistory(rule)
        self.late, self.learn = late, learn
        self.gain_gene = gain_gene
        self.outflow_key = outflow_key
        if measure is not None and transition is not None:
            raise ValueError("Choose one way to measure reinforcement")
        self.measure = measure
        self.transition = transition

    def initial(self, layout, genes):
        base = self.model.initial(layout, genes)
        motor = self.motor.initial(layout)
        extra = {} if self.transition is None else self.transition.initial(layout)
        if base.keys() & motor.keys() or extra.keys() & (base.keys() | motor.keys()):
            raise ValueError("The motor needs its own private fields")
        return {**base, **motor, **extra}

    def forward(self, observations, memory, genes, rng):
        sites = observations["sites"]
        levels = observations["internal"] * self.scale
        exported = None
        if self.outflow_key is not None:
            observations = dict(observations)
            exported = observations.pop(self.outflow_key)
            if exported.shape != observations["internal"].shape:
                raise ValueError("Report outflow in the same channels as reserves")
            exported = exported * self.scale
        history = memory
        private, diagnostics = {}, {}
        if self.transition is not None:
            result = self.transition(levels, exported, genes, memory)
            measurement, outflow = result.current, result.offset
            history = {**memory, "measurement": result.previous}
            private, diagnostics = result.memory, result.signals
        elif self.measure is None:
            measurement = levels.sum(-1)
            outflow = None if exported is None else exported.sum(-1)
        else:
            measurement, outflow = self.measure(levels, exported, genes)
        gain = None if self.gain_gene is None else genes[self.gain_gene]
        if not self.learn:
            gain = torch.zeros_like(measurement)
        bias, features, updated = self.motor.adapt(
            history,
            measurement,
            sites.shape[-2] + 1,
            gain=gain,
            late=self.late,
            outflow=outflow,
        )
        draw = rng.uniform(*sites.shape[:2], dtype=sites.dtype)
        response = self.model.step(observations, memory, draw=draw, motor_bias=bias)
        action = response.actions["intake"]
        motor = self.motor.remember(
            memory, updated, features, response.signals["probability"], action
        )
        return Decision(
            response.actions,
            {**response.memory, **motor, **private},
            {
                **diagnostics,
                **response.signals,
                "sensitivity": updated["sensitivity"],
                "motor_bias": bias,
            },
        )
