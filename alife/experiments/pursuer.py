"""Can a learned response to one injury help against a live, reactive body?"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
from alife.spatial import circle, normalize

FOCAL = "observer"
OTHER = "pursuer"
FIRST = 6
REPORTS = ("accurate", "silent", "opposite")


@dataclass(frozen=True)
class Encounter:
    speed: float = 0.085
    turn: float = 0.2
    recovery: int = 12
    thrust: float = 0.065
    steps: int = 96
    worlds: int = 128
    seed: int = 114011
    side: float = 5.0

    def __post_init__(self):
        if (
            min(self.worlds, self.steps, self.thrust, self.speed) < 0
            or self.worlds < 1
            or self.steps <= FIRST + 1
            or not 0 <= self.turn <= math.pi
            or self.recovery < 1
            or self.speed == 0
        ):
            raise ValueError("Invalid encounter")

    def habitat(self):
        return Basin(
            side=self.side,
            cells=8,
            capacity=0.0,
            efficiency=1.0,
            budget=Budget(
                founder_energy=3.5,
                capacity=8.0,
                reproduce=False,
                lifespan=self.steps + 1,
            ),
        )


class FollowImage(Controller):
    """Programmed comparison. Turn toward the first optical moment if resolved."""

    def __init__(self, rays, turn):
        super().__init__()
        self.register_buffer("rays", circle(rays))
        self.turn = turn
        self.intro = True

    def forward(self, observations, memory, genes, rng):
        vel = observations["velocity"]
        heading = normalize(vel)
        image = observations["proximity"] * observations["present"]
        target = image @ self.rays
        cross = heading[..., 0] * target[..., 1] - heading[..., 1] * target[..., 0]
        along = (heading * target).sum(-1)
        limit = 0.0 if self.intro else self.turn
        turn = torch.atan2(cross, along).clamp(-limit, limit)
        turn = torch.where(target.norm(dim=-1) > 1e-4, turn, 0.0)
        sideways = torch.stack([-heading[..., 1], heading[..., 0]], -1)
        direction = heading * turn.cos().unsqueeze(
            -1
        ) + sideways * turn.sin().unsqueeze(-1)
        return Decision(
            {"thrust": direction, "pump": torch.ones_like(along)}, {}, {"turn": turn}
        )


class Exposure(Controller):
    """Rest through the first contact, then alter at most one sensory reading."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.intro = True
        self.report = "accurate"
        self.override = None

    def initial(self, layout, genes):
        return self.model.initial(layout, genes)

    def forward(self, observations, memory, genes, rng):
        feedback = observations["feedback"]
        if self.report != "accurate":
            alt = (
                feedback.flip(-1)
                if self.report == "opposite"
                else torch.zeros_like(feedback)
            )
            observations = {**observations, "feedback": alt}
        draw = rng.uniform(*feedback.shape[:2], dtype=feedback.dtype)
        return self.model.step(
            observations,
            memory,
            genes,
            draw=draw,
            intervention=self.model.intervention,
            forced=torch.zeros_like(draw, dtype=torch.long)
            if self.intro
            else self.override,
        )


def calibration(world):
    return Senses(
        rays=world["rays"],
        reach=world["reach"],
        measure_speed=world.get("measure_speed", False),
        speed_zero=world.get("speed_zero", 0.0),
        speed_scale=world.get("speed_scale", 0.1),
    )


def build(model, senses, cfg, *, debug=False):
    settings = cfg.habitat()
    focal = Physique(radius=0.085, speed=cfg.thrust, basal=0.0, work=0.004)
    visitor = Physique(
        radius=0.115,
        speed=cfg.speed,
        extract=1.0,
        refractory=cfg.recovery,
        work=0.0,
        basal=0.0,
    )
    return Engine(
        OpenField(settings, {FOCAL: 1, OTHER: 1}),
        {
            FOCAL: Organism(
                1,
                Surroundings(settings, senses),
                Exposure(model),
                Membrane(settings, focal),
            ),
            OTHER: Organism(
                1,
                Surroundings(settings),
                FollowImage(Senses.rays, cfg.turn),
                Membrane(settings, visitor),
            ),
        },
        debug=debug,
    )


def phase(sim, tick, report="accurate"):
    if report not in REPORTS:
        raise ValueError("Unknown first feedback")
    focal = sim.groups[FOCAL].controller
    focal.override = None
    focal.intro = tick <= FIRST
    sim.groups[OTHER].controller.intro = focal.intro
    focal.report = report if tick == FIRST + 1 else "accurate"


def start(sim, cfg):
    """Arrange equal-time inbound contact. Both bodies remain in the field."""
    state = sim.start(cfg.worlds, seed=cfg.seed)
    a, b = state.groups[FOCAL].body, state.groups[OTHER].body
    stream = RandomStream(cfg.seed, "cpu", "first")
    direction = normalize(stream.fork("direction").normal(cfg.worlds, 1, 2)).to(
        state.device
    )
    distance = 0.2 + cfg.speed * (FIRST + 0.5)
    a["position"].fill_(cfg.side / 2)
    b["position"] = a["position"] + direction * distance
    b["velocity"] = -direction * cfg.speed
    for k, body in ((FOCAL, a), (OTHER, b)):
        body["material"] = normalize(stream.fork(k).normal(cfg.worlds, 1, 6)).to(
            state.device
        )
    return state


@torch.inference_mode()
def expose(sim, cfg):
    state = start(sim, cfg)
    for t in range(FIRST + 1):
        phase(sim, t)
        step = sim(state)
        state = step.state
        debit = step.records[FOCAL].events["injury"]
        torch.testing.assert_close(debit, torch.full_like(debit, float(t == FIRST)))
    return state


@torch.inference_mode()
def follow(sim, cfg, initial, report, *, commands=None, observe=None):
    if commands is not None and (
        commands.dtype != torch.long
        or commands.shape != (cfg.recovery, cfg.worlds, 1)
        or commands.device != initial.device
        or ((commands < 0) | (commands > 8)).any()
    ):
        raise ValueError("Expected one forced movement per body and recovery tick")
    state = initial
    life = torch.zeros(cfg.worlds, device=state.device, dtype=torch.long)
    new_hit = torch.full_like(life, cfg.steps)
    approach = []
    loss = torch.zeros_like(life, dtype=torch.float32)
    turns = loss.clone()
    attempts = loss.clone()
    for t in range(FIRST + 1, cfg.steps):
        phase(sim, t, report)
        if commands is not None and t <= FIRST + cfg.recovery:
            sim.groups[FOCAL].controller.override = commands[t - FIRST - 1]
        a, b = state.groups[FOCAL], state.groups[OTHER]
        step = sim(state)
        if observe is not None:
            observe(state, step)
        r = step.records[FOCAL]
        injury = r.events["injury"][:, 0]
        life += a.alive[:, 0]
        new_hit = torch.where((injury > 0) & new_hit.eq(cfg.steps), t, new_hit)
        loss += injury
        turns += step.records[OTHER].signals["turn"][:, 0].abs() * a.alive[:, 0]
        attempts += r.intents["effort"][:, 0]
        if t <= FIRST + cfg.recovery:
            direction = normalize(
                sim.habitat.cfg.box.displacement(
                    b.body["position"] - a.body["position"]
                )
            )
            velocity = r.intents["velocity"]
            approach.append((direction * velocity).sum(-1)[:, 0])
        state = step.state
    focal = state.groups[FOCAL]
    return {
        "life": life,
        "survival": focal.alive[:, 0],
        "injury": loss,
        "next": new_hit,
        "effort": attempts,
        "reserve": focal.body["energy"][:, 0],
        "turns": turns,
        "approach": torch.stack(approach).mean(0),
    }


@torch.inference_mode()
def test_branches(model, senses, cfg, device="cpu", *, reports=REPORTS):
    sim = build(model, senses, cfg).to(device)
    state = expose(sim, cfg)
    return {report: follow(sim, cfg, state, report) for report in reports}
