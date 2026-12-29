"""A small recurrent motor controller with separately inspectable state."""

from __future__ import annotations

import torch

from alife.core import Controller, Decision


def parameters(inputs=6, units=4):
    """Dense inputs, hidden recurrence and a scalar output, each with bias."""
    return units * (inputs + units + 2) + 1


def motor(readings, state, weights, *, recurrent=True):
    """Shared weights or one row per animal. Observations have no world frame."""
    h = state.shape[-1]
    x = torch.cat((readings, state if recurrent else torch.zeros_like(state)), dim=-1)
    w = weights[..., : -h - 1].unflatten(-1, (h, x.shape[-1] + 1))
    hidden = torch.tanh((w[..., :-1] * x.unsqueeze(-2)).sum(-1) + w[..., -1])
    yaw = torch.tanh((hidden * weights[..., -h - 1 : -1]).sum(-1) + weights[..., -1])
    return yaw, hidden


class Turning(Controller):
    """One scalar motor request. The receiving body sets the turning limit."""

    def __init__(self, weights, *, recurrent=True, inputs=6, units=4):
        super().__init__()
        if weights.ndim not in (1, 2) or weights.shape[-1] != parameters(inputs, units):
            raise ValueError("Use a full row of motor weights per controller")
        self.register_buffer("weights", weights)
        self.recurrent = recurrent
        self.units = units

    def initial(self, layout, genes):
        return {"hidden": layout.zeros(self.units)}

    def forward(self, observations, memory, genes, rng):
        yaw, h = motor(
            observations["readings"],
            memory["hidden"],
            self.weights,
            recurrent=self.recurrent,
        )
        return Decision({"turn": yaw}, {"hidden": h})
