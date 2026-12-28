"""Intervene on the activity and direction components of a motor distribution."""

from __future__ import annotations

import torch

from alife.core import Controller, Decision, select
from alife.neural.sites import categorical


def movement_logits(activity, direction):
    """Take rest probability from one categorical motor and active choices from another.

    Action zero is rest. All higher actions share the probability of movement.
    Preserve identical distributions bit for bit when the two inputs coincide.
    """
    if activity.shape != direction.shape or activity.shape[-1] < 2:
        raise ValueError("Expected matching logits for rest and one or more movements")
    go = activity[..., 1:].logsumexp(-1, keepdim=True)
    mixed = torch.cat((activity[..., :1], go + direction[..., 1:].log_softmax(-1)), -1)
    return torch.where((activity == direction).all(-1, keepdim=True), activity, mixed)


class CrossedMotor(Controller):
    """Run two complete private states on the realized sensory history.

    Both controllers must provide unconditioned motor logits. The input to each
    brain excludes the inherited selector. The controller's only persistent
    action history must come from the body or environment. Neither component
    can assume that the command it sampled was physically executed.
    """

    def __init__(self, first, second, *, component, trait="variant"):
        super().__init__()
        if component not in ("full", "activity", "direction", "none"):
            raise ValueError("Choose full, activity, direction or none")
        self.first = first
        self.second = second
        self.component = component
        self.trait = trait

    def split(self, genes):
        use = genes[self.trait]
        if use.dtype != torch.bool or use.ndim != 2:
            raise ValueError("Use a boolean selector for each body")
        return use, {k: v for k, v in genes.items() if k != self.trait}

    @staticmethod
    def pack(left, right):
        return {
            **{"a." + k: v for k, v in left.items()},
            **{"b." + k: v for k, v in right.items()},
        }

    def initial(self, layout, genes):
        _, other = self.split(genes)
        return self.pack(
            self.first.initial(layout, other), self.second.initial(layout, other)
        )

    def forward(self, observations, memory, genes, rng):
        use, other = self.split(genes)

        def run(brain, name):
            state = {k[2:]: v for k, v in memory.items() if k.startswith(name)}
            return brain(observations, state, other, rng.fork("action"))

        x, y = run(self.first, "a."), run(self.second, "b.")
        a, b = x.signals["logits"], y.signals["logits"]
        if self.component == "full":
            proposed = a
        elif self.component == "none":
            proposed = b
        elif self.component == "activity":
            proposed = movement_logits(a, b)
        else:
            proposed = movement_logits(b, a)
        logits = select(use, proposed, b)
        draw = rng.fork("action").uniform(*use.shape, dtype=logits.dtype)
        motor = categorical(logits.log_softmax(-1).exp(), draw)
        return Decision(
            {"motor": motor}, self.pack(x.memory, y.memory), {"logits": logits}
        )
