"""Small control policies with a shared trainable budget and no location inputs."""

from __future__ import annotations

import torch
from torch import nn

from alife.core import Controller, Decision
from alife.neural.odometry import sample_scores


class SensorPolicy(nn.Module):
    """An actor and critic sharing a feedforward or recurrent representation."""

    def __init__(self, width, actions, hidden, *, recurrent):
        super().__init__()
        if not all(type(n) is int and n > 0 for n in (width, actions, hidden)):
            raise ValueError("Specify positive input, action and hidden widths")
        self.width = width
        self.actions = actions
        self.hidden = hidden
        self.recurrent = recurrent
        self.network = (
            nn.GRUCell(width + actions, hidden)
            if recurrent
            else nn.Sequential(
                nn.Linear(width + actions, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
            )
        )
        self.readout = nn.Linear(hidden, actions + 1)

    def forward(self, sensors, memory):
        if sensors.shape != (*memory["command"].shape, self.width):
            raise ValueError("Expected a sensor vector and previous command per body")
        prior = memory["command"].unsqueeze(-1) == torch.arange(
            self.actions, device=sensors.device
        )
        data = torch.cat((sensors, prior.to(sensors.dtype)), -1)
        if self.recurrent:
            x = self.network(
                data.reshape(-1, data.shape[-1]),
                memory["hidden"].reshape(-1, self.hidden),
            )
            state = {"hidden": x.view(*sensors.shape[:-1], self.hidden)}
            result = self.readout(state["hidden"])
        else:
            state = {}
            result = self.readout(self.network(data))
        return result[..., :-1], result[..., -1], state


class SensorController(Controller):
    """Bind a local chemical encoder and proprioception to a sensor policy."""

    def __init__(self, encoder, network, actions, dimensions):
        super().__init__()
        if actions != network.actions or dimensions < 1:
            raise ValueError("The sensor policy requires consistent motor wiring")
        self.encoder = encoder
        self.network = network

    def initial(self, layout, genes):
        state = {"command": layout.full(-1, dtype=torch.long)}
        if self.network.recurrent:
            state["hidden"] = layout.zeros(self.network.hidden)
        return state

    def forward(self, observations, memory, genes, rng):
        texture = self.encoder.encode(observations["texture"])
        frame = torch.cat(
            (
                texture,
                observations["internal"],
                observations["intake"],
                observations["motion"],
            ),
            -1,
        )
        scores, value, state = self.network(frame, memory)
        command, statistics = sample_scores(
            scores, rng.uniform(*scores.shape, dtype=scores.dtype)
        )
        return Decision(
            {"motor": command},
            {**state, "command": command},
            {**statistics, "scores": scores, "value": value},
        )
