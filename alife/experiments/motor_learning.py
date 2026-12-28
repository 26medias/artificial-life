"""Individual motor learning from a body's own changes in energy."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.core import Controller, Decision, Engine, Organism
from alife.habitats.basin import (
    Basin,
    Membrane,
    OpenField,
    Physique,
    Senses,
    Surroundings,
)
from alife.habitats.resource import Budget
from alife.neural.reinforcement import PrivateActorCritic, TraceRates
from alife.neural.ring import RingActions

GROUP = "learners"
DEFAULT_RATES = TraceRates()


@dataclass(frozen=True)
class Habitat:
    side: float = 4.8
    cells: int = 24
    speed: float = 0.13
    span: float = 0.16
    stock: float = 0.12
    growth: float = 0.03
    aperture: float = 0.065
    basal: float = 0.025
    work: float = 0.004
    initial: float = 24.0
    limit: float = 64.0
    lifespan: int = 2048

    def field(self):
        return Basin(
            side=self.side,
            cells=self.cells,
            growth=self.growth,
            capacity=self.stock,
            budget=Budget(
                founder_energy=self.initial,
                capacity=self.limit,
                lifespan=self.lifespan,
                reproduce=False,
            ),
        )


class Rotated(Membrane):
    """Hidden individual mounting angle, sampled at development. Intake is passive."""

    def develop(self, layout, placement, genes, rng):
        b = super().develop(layout, placement, genes, rng)
        b["mount"] = (8 * rng.fork("individual").uniform(*layout.shape)).long()
        return b

    def forward(self, body, actions, genes, rng):
        choice = actions["motor"]
        mapped = (choice - 1 + body["mount"]) % 8 + 1
        physical = torch.where(choice == 0, choice, mapped)
        return super().forward(
            body,
            {"motor": physical, "open": torch.ones_like(body["energy"])},
            genes,
            rng,
        )


class IntakeLearner(Controller):
    """The policy can read local concentrations and the change in bodily reserve.

    No direction, perceived velocity, coordinates, or assigned motor mapping
    enters the controller. All policy and value coefficients start at zero.
    """

    def __init__(self, rates=DEFAULT_RATES, *, tied=True, scale=0.05, learn=True):
        super().__init__()
        if scale <= 0:
            raise ValueError("Positive units are required")
        self.ring = RingActions(8, tied=tied)
        self.policy = PrivateActorCritic(self.ring.width, 3, rates)
        self.scale = scale
        self.learn = learn

    def initial(self, layout, genes):
        return {**self.policy.initial(layout), "previous": layout.zeros()}

    def features(self, local):
        center = local[..., 0, 0]
        tips = local[..., 1:, :]
        average = tips.mean(-2)
        contrast = tips - average.unsqueeze(-2)
        norm = (
            contrast.square().sum(-2, keepdim=True) + (0.25 * self.scale) ** 2
        ).sqrt()
        actor = self.ring(contrast / norm)
        critic = torch.stack(
            [
                torch.ones_like(center),
                center / self.scale,
                average[..., 0] / self.scale,
            ],
            -1,
        )
        return actor, critic / 3

    def forward(self, obs, memory, genes, rng):
        reserve = obs["energy"]
        choices, features = self.features(obs["local"])
        change = (reserve - memory["previous"]) / self.scale
        draw = rng.uniform(*reserve.shape, dtype=reserve.dtype)
        action, state, signals = self.policy(
            memory,
            choices,
            features,
            change,
            draw,
            learn=self.learn,
            gain=genes.get("plasticity"),
            retention=genes.get("retention"),
        )
        state["previous"] = reserve
        return Decision({"motor": action}, state, signals)


def build(
    cfg=Habitat(), rates=DEFAULT_RATES, *, tied=True, learn=True, debug=False, slots=1
):
    world = cfg.field()
    form = Physique(
        speed=cfg.speed, aperture=cfg.aperture, basal=cfg.basal, work=cfg.work
    )
    organism = Organism(
        slots,
        Surroundings(world, Senses(span=cfg.span)),
        IntakeLearner(rates, tied=tied, learn=learn),
        Rotated(world, form),
    )
    return Engine(OpenField(world, {GROUP: slots}), {GROUP: organism}, debug=debug)


def transplant(state, *, actor=None, mount=None, reset=False):
    """Counterfactual intervention without altering the original individual."""
    pop = state.groups[GROUP]
    memory = pop.memory.copy()
    if reset:
        memory = {k: torch.zeros_like(v) for k, v in memory.items()}
    if actor is not None:
        if actor.shape != memory["actor"].shape:
            raise ValueError("Supply one compatible private policy per life")
        memory["actor"] = actor.clone()
    body = pop.body.copy()
    if mount is not None:
        if (
            mount.shape != body["mount"].shape
            or mount.dtype != torch.long
            or mount.min() < 0
            or mount.max() >= 8
        ):
            raise ValueError("Invalid orientation of the motor")
        body["mount"] = mount.clone()
    edited = replace(pop, body=body, memory=memory)
    return replace(state, groups={**state.groups, GROUP: edited})
