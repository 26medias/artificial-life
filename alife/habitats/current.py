"""A changing current presents persistent local surfaces to a voluntary intake."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from alife.core import (
    Body,
    Engine,
    Founders,
    Habitat,
    Initial,
    Layout,
    Organism,
    Outcome,
    Resolution,
)
from alife.habitats.sampling import SurfaceArray, benefit, sample


@dataclass(frozen=True)
class Current:
    steps: int = 32
    sites: int = 2
    channels: int = 6
    reliable: float = 0.85
    switch: float = 0.075
    persist: float = 0.4
    noise: float = 0.025

    def __post_init__(self):
        if min(self.steps, self.sites, self.channels) < 1 or self.noise < 0:
            raise ValueError("Expected a nonempty surface stream and nonnegative noise")
        if (
            not 0.5 <= self.reliable <= 1
            or not 0 <= self.switch <= 1
            or not 0 <= self.persist <= 1
        ):
            raise ValueError("Invalid probabilities for the current")


@dataclass(frozen=True)
class Flow:
    surfaces: Tensor
    consequences: Tensor
    born: Tensor
    regime: Tensor

    @property
    def layout(self):
        x = self.surfaces
        return Layout(*x.shape[1:3], device=x.device, dtype=x.dtype)

    def copy_(self, other):
        for key, value in vars(self).items():
            value.copy_(getattr(other, key))

    def to(self, device):
        return Flow(**{key: value.to(device) for key, value in vars(self).items()})


def stream(cfg, layout, rng):
    """Generate exogenous patches. Neither sampling nor abstention changes the flow.

    Each lane replaces its surface independently. Retained surfaces keep the
    original mark and consequence. The ordering of lanes at the intake changes
    independently, so an old location need not still indicate the same surface.
    """
    flow, _ = traced_stream(cfg, layout, rng)
    return flow


def traced_stream(cfg, layout, rng):
    """Also return the source lane at each port for an independent observer.

    The pair (source lane, birth tick) identifies an uninterrupted surface.
    Keep the lane outside Flow and the data supplied to receptors.
    """
    base = (cfg.steps, *layout.shape)
    shape = (*base, cfg.sites)

    def uniform(key, dims=shape):
        return rng.fork(key).uniform(*dims, dtype=layout.dtype)

    start = uniform("initial", layout.shape) < 0.5
    changes = uniform("change", base) < cfg.switch
    # The first transition is absent. Do not condition sampling on regime.
    regime = (changes.long().cumsum(0) - changes[:1].long()).remainder(2).bool() ^ start
    chance = torch.where(regime.unsqueeze(-1), cfg.reliable, 1 - cfg.reliable)
    new_good = uniform("effect") < chance
    fresh = uniform("turnover") >= cfg.persist
    times = torch.arange(cfg.steps, device=layout.device)[:, None, None, None]
    born = (fresh.long() * times).cummax(0).values
    order = uniform("arrangement").argsort(-1)
    signature = 2 * uniform("signature", (*shape, cfg.channels)) - 1
    mark = signature.gather(0, born[..., None].expand_as(signature))
    surfaces = mark.gather(-2, order[..., None].expand_as(mark))
    variation = rng.fork("noise").normal(*surfaces.shape, dtype=layout.dtype)
    surfaces = surfaces + cfg.noise * variation
    good = new_good.gather(0, born).gather(-1, order)
    effect = torch.stack((good, ~good), -1).to(layout.dtype)
    return Flow(surfaces, effect, born.gather(-1, order), regime), order


def contact(effects, command):
    """Zero closes all ports. Positive commands address a port, starting at one."""
    sampled = sample(effects, (command - 1).clamp_min(0))
    return sampled * command.ne(0).unsqueeze(-1)


class Aperture(Body):
    def develop(self, layout, placement, genes, rng):
        return {"feedback": layout.zeros(2), "balance": layout.zeros()}

    def forward(self, body, actions, genes, rng):
        return {"open": actions["intake"]}


class Inflow(Habitat):
    name = "bodies"

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def start(self, layouts, rng):
        layout = layouts[self.name]
        flow = stream(self.cfg, layout, rng)
        return Initial(
            {k: v.transpose(0, 1) for k, v in vars(flow).items()},
            {self.name: Founders(layout.founders())},
        )

    def forward(self, state, intents, rng):
        if state.tick >= self.cfg.steps:
            raise ValueError("Current has ended")
        pop = state.groups[self.name]
        feedback = contact(
            state.fields["consequences"][:, state.tick], intents[self.name]["open"]
        )
        net = benefit(feedback)
        return Resolution(
            state.fields,
            {
                self.name: Outcome(
                    {"feedback": feedback, "balance": pop.body["balance"] + net},
                    pop.alive,
                    events={"net": net, "touch": feedback},
                )
            },
        )


def build(cfg, brain, *, slots=1, debug=False):
    world = Inflow(cfg)
    return Engine(
        world,
        {world.name: Organism(slots, SurfaceArray(), brain, Aperture())},
        debug=debug,
    )
