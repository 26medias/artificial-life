"""Vectorized 2D pursuit assay. One row per independent world."""

import torch

from .model import Body, Genome

STEPS = 32


def length(v):
    return v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def unit(v):
    return v / length(v)


def perpendicular(v):
    return torch.stack((-v[:, 1], v[:, 0]), -1)


def project(v, axis):
    return (v * axis).sum(-1, keepdim=True)


def senses(distance, closing, hue, food_x, food_y, vel_x, vel_y):
    return torch.cat(
        (
            distance,
            closing,
            hue,
            food_x,
            food_y,
            vel_x,
            vel_y,
            distance.square(),
            torch.exp(-4 * (food_x.square() + food_y.square())),
            closing * distance,
        ),
        -1,
    )


class Arena:
    def __init__(self, n, device, genes=None):
        self.genes = genes or Genome()
        self.rand = lambda: torch.rand(n, 1, device=device)
        # The dangerous phenotype is independently randomized for each lifetime.
        self.danger = self.sign()
        self.body = Body(self.danger, self.genes)
        self.start(self.sign())

    def sign(self):
        return (self.rand() > 0.5).float() * 2 - 1

    def direction(self):
        angle = 6.283185307 * self.rand()
        return torch.cat((angle.cos(), angle.sin()), -1)

    def start(self, hue):
        self.body.reset()
        self.hue = hue
        self.pos = torch.zeros_like(hue).expand(-1, 2)
        self.velocity = self.pos
        self.other = self.direction() * (0.85 + 0.25 * self.rand())
        self.target = self.direction() * (0.16 + 0.16 * self.rand())
        self.speed = 0.042 + 0.018 * self.rand()
        self.hit = torch.zeros_like(hue, dtype=torch.bool)
        self.harvest = self.effort = torch.zeros_like(hue)

    def observe(self, brain, mode="full"):
        delta = self.other - self.pos
        self.axis = unit(delta)
        self.side = perpendicular(self.axis)
        food = self.target - self.pos
        vx = project(self.velocity, self.axis)
        sensory = senses(
            length(delta).clamp(max=2) - 1,
            (self.speed + vx) * 8,
            self.hue,
            project(food, self.axis).tanh(),
            project(food, self.side).tanh(),
            vx * 12,
            project(self.velocity, self.side) * 12,
        )
        return brain.observe(sensory, self.body, mode)

    def step(self, command, injury_cost=4.0):
        body = self.body
        motor = command / length(command).clamp_min(1)
        move = self.axis * motor[:, :1] + self.side * motor[:, 1:]
        self.velocity = 0.35 * self.velocity + 0.65 * self.genes.speed * move
        self.pos = self.pos + self.velocity
        self.other = self.other - self.axis * self.speed
        self.contact = length(self.other - self.pos) < 0.115
        injury = self.contact & (self.hue == self.danger) & ~self.hit
        self.hit = self.hit | injury
        body.remember(injury)
        body.pain = torch.maximum(0.7 * body.pain, injury.float())
        body.food = torch.exp(
            -24 * (self.target - self.pos).square().sum(-1, keepdim=True)
        )
        cost = motor.square().sum(-1, keepdim=True)
        body.energy = (
            body.energy
            + 0.02 * body.food
            - self.genes.metabolism * cost
            - 0.25 * injury.float()
        ).clamp(0, 1)
        self.harvest = self.harvest + body.food
        self.effort = self.effort + cost
        return 0.065 * body.food - 0.016 * cost - injury_cost * injury.float()
