"""An identification assay for private learning from sampled materials."""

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
    RandomStream,
    Resolution,
    Sensor,
)


@dataclass(frozen=True)
class Trial:
    steps: int = 32
    materials: int = 6
    sites: int = 3
    features: int = 6
    noise: float = 0.09
    change: str = "reverse"
    probability: float = 0.75
    jitter: int = 3
    scrambled: bool = False

    def __post_init__(self):
        if (
            min(self.steps, self.sites, self.features) < 1
            or self.materials < self.sites
        ):
            raise ValueError("Trials require at least one site and enough materials")
        if self.materials % 2:
            raise ValueError("Balanced effects require an even material count")
        if self.noise < 0 or not 0 <= self.probability <= 1 or self.jitter < 0:
            raise ValueError("Invalid trial parameters")
        if self.change not in {"reverse", "redraw", "fixed", "pair"}:
            raise ValueError("Unknown contingency change")


@dataclass(frozen=True)
class Schedule:
    """Rollouts are time-major. Only 'sites[t]' reaches the external sensor."""

    sites: Tensor
    effects: Tensor
    change: Tensor

    @property
    def layout(self):
        return Layout(
            *self.sites.shape[1:3], device=self.sites.device, dtype=self.sites.dtype
        )

    def copy_(self, other: Schedule):
        for key, value in vars(other).items():
            getattr(self, key).copy_(value)


def offered(trial: Trial, layout: Layout, rng: RandomStream) -> Schedule:
    """Randomly re-assign effects and material signatures in every life.

    The schedule is exogenous. Different actions affect only which site is
    sampled. No choices or policy state determine future material availability.
    """
    worlds, slots = layout.shape
    t, m, s, f = trial.steps, trial.materials, trial.sites, trial.features
    dims = (worlds, slots)

    def uniform(name, *shape):
        return rng.fork(name).uniform(*shape, dtype=layout.dtype)

    signature = 2 * uniform("material", *dims, m, f) - 1
    ranks = uniform("assignment", *dims, m).argsort(-1)
    assignment = ranks < m // 2
    if trial.change == "redraw":
        second = uniform("next", *dims, m).argsort(-1) < m // 2
    elif trial.change == "pair":
        # Exchange one randomly selected positive and negative assignment.
        second = assignment ^ ((ranks == 0) | (ranks == m - 1))
    else:
        second = ~assignment
    changes = uniform("changes", *dims) < (
        0 if trial.change == "fixed" else trial.probability
    )
    offset = (uniform("offset", *dims) * (2 * trial.jitter + 1)).long() - trial.jitter
    start = (offset + t // 2).clamp(1, max(1, t - 1))
    start = torch.where(changes, start, t)
    phase = torch.arange(t, device=layout.device)[:, None, None] >= start
    good = torch.where(phase[..., None], second, assignment)
    order = uniform("locations", t, *dims, m).argsort(-1)[..., :s]
    actual = good.gather(-1, order)
    effects = torch.stack([actual, ~actual], -1).to(layout.dtype)
    if trial.scrambled:
        order = uniform("scrambled", t, *dims, m).argsort(-1)[..., :s]
    sites = signature.expand(t, -1, -1, -1, -1).gather(
        -2, order[..., None].expand(-1, -1, -1, -1, f)
    )
    noise = rng.fork("noise").normal(*sites.shape, dtype=layout.dtype)
    return Schedule(sites + trial.noise * noise, effects, start)


def sample(effects: Tensor, choice: Tensor):
    return effects.gather(
        -2, choice[..., None, None].expand(*choice.shape, 1, effects.shape[-1])
    ).squeeze(-2)


def benefit(effect: Tensor) -> Tensor:
    return effect[..., 0] - effect[..., 1]


class Sampler(Body):
    """Point the intake at one local site. No choice is privileged."""

    def develop(self, layout, placement, genes, rng):
        return {"feedback": layout.zeros(2), "balance": layout.zeros()}

    def forward(self, body, actions, genes, rng):
        return {"sample": actions["site"]}


class SurfaceArray(Sensor):
    def forward(self, state, group, rng):
        if not 0 <= state.tick < state.fields["surfaces"].shape[1]:
            raise ValueError("No surface observations left in this sequence")
        return {
            "sites": state.fields["surfaces"][:, state.tick],
            "feedback": state.groups[group].body["feedback"],
        }


class Carousel(Habitat):
    """Replace the exposed surfaces after each decision in an isolated trial."""

    name = "subjects"

    def __init__(self, trial: Trial):
        super().__init__()
        self.trial = trial

    def start(self, layouts, rng):
        layout = layouts[self.name]
        schedule = offered(self.trial, layout, rng)
        return Initial(
            {
                "surfaces": schedule.sites.transpose(0, 1),
                "outcomes": schedule.effects.transpose(0, 1),
                "change": schedule.change,
            },
            {self.name: Founders(layout.founders())},
        )

    def forward(self, state, intents, rng):
        group = state.groups[self.name]
        effect = sample(
            state.fields["outcomes"][:, state.tick], intents[self.name]["sample"]
        )
        gain = benefit(effect)
        result = Outcome(
            {"feedback": effect, "balance": group.body["balance"] + gain},
            group.alive,
            events={"net": gain},
        )
        return Resolution(state.fields, {self.name: result})


def assay(controller, trial: Trial, slots: int = 1, *, debug=False):
    world = Carousel(trial)
    organism = Organism(slots, SurfaceArray(), controller, Sampler())
    return Engine(world, {world.name: organism}, debug=debug)
