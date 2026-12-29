"""Let inherited optical connections and remembered contacts act together."""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F

from alife.core import Controller, Genome, Trait
from alife.neural.heredity import project_sites

TRAITS = ("connections", "marker")


def genome(inputs=6, outputs=3, *, mutation=0.16, bound=1.5):
    """A second set of connections takes independent draws in the same family."""
    if min(inputs, outputs) < 1:
        raise ValueError("Use nonempty input and output arrays")
    links = Trait(
        0,
        shape=(outputs, inputs),
        probability=1 / (inputs * outputs),
        mutation=mutation,
        low=-bound,
        high=bound,
    )
    return Genome(**dict.fromkeys(TRAITS, links))


class Disposition(Controller):
    """Add a local optical contribution to two paths out of association memory.

    Normal operation uses one inherited matrix per body. A batch of fixed
    matrices can be supplied instead for testing newly developed individuals
    in the one-body visual course. Nothing is written into the private state
    by this projection. Memory still responds to actual contact.
    """

    def __init__(self, brain, *, express="connections", fixed=None):
        super().__init__()
        if express not in (*TRAITS, "none"):
            raise ValueError("Unknown set of inherited connections")
        if fixed is not None and express != "connections":
            raise ValueError("Specify the connections directly or choose a gene")
        self.brain = brain
        self.express = express
        self.register_buffer("fixed", None if fixed is None else fixed.detach().clone())

    def initial(self, layout, genes):
        return self.brain.initial(layout, {})

    def step(self, obs, memory, *, links=None, intervention="intact", **options):
        if links is None:
            links = self.fixed
        if links is None:
            raise ValueError("Missing optical connections")
        light = F.normalize(obs["spectrum"], dim=-1, eps=1e-6)
        offset = project_sites(light, links).tanh()
        if intervention == "no_vision":
            offset = torch.zeros_like(offset)
        result = self.brain.step(
            obs, memory, intervention=intervention, association_offset=offset, **options
        )
        return replace(result, signals={**result.signals, "offset": offset})

    def forward(self, observations, memory, genes, rng):
        if self.fixed is not None:
            raise ValueError("Use inherited traits in a population")
        links = (
            torch.zeros_like(genes["connections"])
            if self.express == "none"
            else genes[self.express]
        )
        feedback = observations["feedback"]
        draw = (
            None
            if self.brain.greedy
            else rng.uniform(*feedback.shape[:2], dtype=feedback.dtype)
        )
        return self.step(
            observations,
            memory,
            links=links,
            draw=draw,
            intervention=self.brain.intervention,
        )
