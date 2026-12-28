"""Private learning of two simultaneous motor choices in a physical population."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.core import Controller, Decision, Engine, Organism, RandomStream
from alife.habitats.basin import (
    Basin,
    Membrane,
    OpenField,
    Physique,
    Senses,
    Surroundings,
)
from alife.habitats.resource import Budget
from alife.neural.reinforcement import FactoredActorCritic, TraceRates
from alife.neural.ring import RingActions
from alife.spatial import circle

GROUP = "inhabitants"
DEFAULT_RATES = TraceRates()
CASES = ("intact", "sealed", "no_image", "no_touch", "no_odor", "uniform")
DISTANCES = (0.20, 0.33, 0.70, 1.40)


@dataclass(frozen=True)
class Ecology:
    """Physical settings belong to the test habitat, separate from the learner."""

    side: float = 3.2
    cells: int = 16
    stock: float = 0.08
    growth: float = 0.05
    basal: float = 0.010
    work: float = 0.003
    aperture: float = 0.04
    speed: float = 0.10
    radius: float = 0.125
    reach: float = 1.0
    span: float = 0.13
    flux: float = 0.055
    cost: float = 0.006
    efficiency: float = 0.90
    trail: float = 0.025
    initial: float = 512.0
    limit: float = 1024.0
    lifetime: int = 2048

    def field(self):
        return Basin(
            side=self.side,
            cells=self.cells,
            channels=1,
            chemicals=1,
            capacity=self.stock,
            growth=self.growth,
            efficiency=self.efficiency,
            budget=Budget(
                founder_energy=self.initial,
                capacity=self.limit,
                lifespan=self.lifetime,
                reproduce=False,
            ),
        )

    def body(self, sealed=False):
        power = 0.0 if sealed else self.flux
        return Physique(
            radius=self.radius,
            speed=self.speed,
            basal=self.basal,
            work=self.work,
            aperture=self.aperture,
            extract=power,
            offer=power,
            pump_cost=self.cost,
        )

    def senses(self):
        return Senses(rays=8, reach=self.reach, tips=8, span=self.span)


class JointLearner(Controller):
    """Both action distributions use the same private temporal difference.

    Motion depends on contrasts around the ring. Pump logits can depend on
    summary statistics of the same measurements. Reserve is feedback for
    learning only. No pump outcome directly changes a future movement if
    weights are frozen and the body is solvent.
    """

    channels = 7
    scalars = 9

    def __init__(self, case="intact", *, learn=True, rates=DEFAULT_RATES):
        super().__init__()
        if case not in CASES:
            raise ValueError("Unknown sensory or learning intervention")
        self.case = case
        self.learn = learn and case != "uniform"
        self.ring = RingActions(8, self.channels)
        self.policy = FactoredActorCritic(
            {"motor": self.ring.width, "pump": 3 * self.scalars}, self.scalars, rates
        )
        directions = circle(8)
        self.register_buffer("directions", directions)
        self.register_buffer(
            "tangent", torch.stack((-directions[:, 1], directions[:, 0]), -1)
        )
        self.register_buffer("sign", torch.tensor([0.0, 1.0, -1.0]))
        self.register_buffer("identity", torch.eye(3))

    def initial(self, layout, genes):
        return {**self.policy.initial(layout), "previous": layout.zeros()}

    def features(self, obs):
        return self.inputs(obs)[0]

    def inputs(self, obs):
        """Return the action basis, each scaled site and the two central readings."""
        stock = obs["local"][..., 0] / 0.05
        tracer = torch.tanh(obs["odor"][..., 0] / 0.05)
        seen = obs["present"].to(stock.dtype)
        near = obs["proximity"]
        touch = obs["touch"].to(stock.dtype)
        motion = obs["motion"] / 0.2
        if self.case == "no_image":
            seen = torch.zeros_like(seen)
            near = torch.zeros_like(near)
            motion = torch.zeros_like(motion)
        if self.case in ("no_image", "no_touch"):
            touch = torch.zeros_like(touch)
        if self.case == "no_odor":
            tracer = torch.zeros_like(tracer)
        radial = (motion * self.directions).sum(-1)
        lateral = (motion * self.tangent).sum(-1)
        readings = torch.stack(
            [
                stock[..., 1:],
                tracer[..., 1:],
                seen,
                near,
                radial,
                lateral,
                touch,
            ],
            -1,
        )
        delta = readings - readings.mean(-2, keepdim=True)
        # Every ray contributes. The floor bounds the effect of weak contrasts.
        norm = (delta.square().sum(-2, keepdim=True) + 0.25**2).sqrt()
        motor = self.ring(delta / norm)
        context = torch.stack(
            [
                torch.ones_like(stock[..., 0]),
                stock[..., 0],
                stock[..., 1:].mean(-1),
                tracer[..., 0],
                tracer[..., 1:].mean(-1),
                seen.mean(-1),
                near.amax(-1),
                radial.mean(-1),
                touch.amax(-1),
            ],
            -1,
        )
        pump = (context[..., None, None, :] * self.identity[..., None]).flatten(-2)
        basis = {"motor": motor, "pump": pump * 0.75}, context / 3
        return basis, readings, torch.stack((stock[..., 0], tracer[..., 0]), -1)

    def forward(self, obs, memory, genes, rng):
        reserve = obs["energy"]
        choices, features = self.features(obs)
        draws = {
            k: rng.fork(k).uniform(*reserve.shape, dtype=reserve.dtype) for k in choices
        }
        feedback = (reserve - memory["previous"]) / 0.05
        actions, new, signals = self.policy(
            memory, choices, features, feedback, draws, learn=self.learn
        )
        new["previous"] = reserve
        return Decision(
            {
                "motor": actions["motor"],
                "pump": self.sign[actions["pump"]],
                "open": torch.ones_like(reserve),
            },
            new,
            signals,
        )


def build(case="intact", *, cfg=Ecology(), slots=6, learn=True, debug=False):
    field = cfg.field()
    group = Organism(
        slots,
        Surroundings(field, cfg.senses()),
        JointLearner(case, learn=learn),
        Membrane(field, cfg.body(case == "sealed"), material=[1.0], trace=[cfg.trail]),
    )
    habitat = OpenField(field, {GROUP: slots})
    habitat.grid = replace(habitat.grid, ordered_deposits=True)
    return Engine(habitat, {GROUP: group}, debug=debug)


def implant(state, actor):
    pop = state.groups[GROUP]
    if actor.shape != pop.memory["actor"].shape or actor.device != state.device:
        raise ValueError("Provide private weights for precisely the new cohort")
    return replace(
        state,
        groups={GROUP: replace(pop, memory={**pop.memory, "actor": actor.clone()})},
    )


@torch.inference_mode()
def probe(case, actor, cfg=Ecology()):
    """Use real optical measurements. No simulated placement enters the policy."""
    sim = build(case, cfg=cfg, slots=2, learn=False).to(actor.device)
    pair = sim.start(1)
    pair = replace(
        pair,
        fields={
            **pair.fields,
            "stock": torch.full_like(pair.fields["stock"], cfg.stock / 2),
            "odor": torch.zeros_like(pair.fields["odor"]),
        },
    )
    pop = pair.groups[GROUP]
    specimen = sim.groups[GROUP]
    brain = specimen.controller
    # All actors encounter the same measured image. Read out only their logits.
    rng = RandomStream(0, actor.device)
    readings = []
    for d in DISTANCES:
        positions = []
        for bearing in brain.directions:
            centers = torch.full_like(pop.body["position"], cfg.side / 2)
            centers[:, 1] += bearing * d
            local = replace(pop, body={**pop.body, "position": centers})
            obs = specimen.sensor(replace(pair, groups={GROUP: local}), GROUP, rng)
            choices, _ = brain.features(obs)
            logits = {
                k: (choices[k][0, 0] * weights.unsqueeze(-2)).sum(-1)
                for k, weights in brain.policy.parts(actor).items()
            }
            pull = logits["pump"].softmax(-1)
            motor = logits["motor"].softmax(-1)
            approach = ((motor[..., 1:] @ brain.directions) * bearing).sum(-1)
            positions.append(torch.stack((pull[..., 1], pull[..., 2], approach), -1))
        readings.append(torch.stack(positions, -2).mean(-2))
    return torch.stack(readings, -2)
