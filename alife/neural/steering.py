"""An inherited, reflection-symmetric neural policy for angular receptors."""

from __future__ import annotations

import torch

from alife.core import Controller, Decision
from alife.spatial import circle


class AngularPolicy(Controller):
    """Learn a per-ray signed motor contribution with no named social inputs.

    Reflection reverses the turn. Empty panoramas give zero motor output.
    The per-ray mapping itself is a free one-hidden-layer neural network.
    """

    width = 6

    def __init__(self, rays: int, hidden: int = 5, *, velocity_scale=0.13):
        super().__init__()
        if rays < 3 or hidden < 1 or velocity_scale <= 0:
            raise ValueError("Invalid angular policy dimensions")
        self.register_buffer("directions", circle(rays))
        self.register_buffer("mirror", torch.tensor([1.0, 1.0, 1.0, -1.0, 1.0, -1.0]))
        self.hidden = hidden
        self.velocity_scale = velocity_scale

    @property
    def dimensions(self):
        return (self.width + 2) * self.hidden

    def forward(self, observations, memory, genes, rng):
        p = observations["proximity"]
        features = torch.cat(
            [
                p[..., None],
                2 * observations["material"] - 1,
                self.directions.expand(*p.shape, 2),
                observations["motion"] / self.velocity_scale,
            ],
            -1,
        )
        parameters = genes["steering"].unflatten(-1, (self.width + 2, self.hidden))
        w = parameters[..., : self.width, :]
        bias = parameters[..., self.width : self.width + 1, :]
        out = parameters[..., -1, :]
        joined = torch.cat([features, features * self.mirror], -2)
        right, left = (joined @ w + bias).tanh().chunk(2, -2)
        votes = ((right - left) * out.unsqueeze(-2)).sum(-1) * observations["present"]
        turn = (0.65 * votes.sum(-1)).tanh()
        return Decision({"turn": turn}, signals={"votes": votes})
