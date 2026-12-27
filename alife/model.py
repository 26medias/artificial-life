"""Shared neural weights and the state of a batch of individual animals."""

from dataclasses import dataclass

import torch
from torch import nn


def mlp(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs)
    )


class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mlp(10, 32, 8)
        self.decoder = mlp(8, 32, 10)
        # Three sensory frames, recalled injury, and current pain.
        self.gland = mlp(26, 32, 2)
        # Six egocentric signals, four explicit affect axes, four latent signals.
        self.actor = mlp(14, 48, 2)
        self.critic = mlp(14, 64, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.6))

    def secrete(self, history, recall, pain):
        hidden = self.gland[0](torch.cat((*history, recall, pain), -1)).tanh()
        return self.gland[2](hidden).sigmoid(), hidden[:, :4]

    def observe(self, sensory, body, mode="full"):
        z = self.encoder(sensory)
        decoded = self.decoder(z)
        if not body.history:
            body.history = [z, z]
        body.history = [*body.history[-2:], z]
        # A one-slot episodic store. Its key is perceived pigmentation.
        hue = decoded[:, 2:3]
        if mode == "reversed":
            hue = -hue
        match = torch.exp(-2 * (body.key - hue).square())
        recall = body.written * match
        if mode == "amnesia":
            recall = torch.zeros_like(recall)
        release, latent = self.secrete(body.history, recall, body.pain)
        if mode == "no_hormones":
            release = torch.zeros_like(release)
        if mode == "hormones_only":
            _, latent = self.secrete(body.history, torch.zeros_like(recall), body.pain)
        # Leaky integrators with fast onset and different clearance rates.
        body.alarm = 1 - (1 - body.alarm * body.retention) * (1 - release[:, :1])
        body.stress = 1 - (1 - body.stress * 0.95) * (1 - 0.2 * release[:, 1:])
        body.latent = 0.65 * body.latent + 0.35 * latent
        body.recall, body.hue = recall, decoded[:, 2:3]
        valence = body.food - body.stress - body.pain
        arousal = body.alarm
        control = (1 - body.stress) * body.energy
        uncertainty = 4 * recall * (1 - recall)
        if mode == "hormones_only":
            uncertainty = uncertainty * 0
        body.affect = torch.cat((valence, arousal, control, uncertainty), -1)
        return torch.cat((decoded[:, [0, 1, 3, 4, 5, 6]], body.affect, body.latent), -1)


@dataclass
class Genome:
    """Inherited parameters held fixed in the benchmark."""

    retention: float = 0.8
    speed: float = 0.078
    metabolism: float = 0.012


class Body:
    def __init__(self, like, genes):
        self.retention = genes.retention
        self.key = self.written = torch.zeros_like(like)
        self.reset()

    def reset(self):
        zero = torch.zeros_like(self.key)
        self.alarm = self.stress = self.pain = self.food = zero
        self.energy = torch.ones_like(zero)
        self.latent = zero.expand(-1, 4)
        self.history = []

    def remember(self, injury):
        self.key = torch.where(injury, self.hue, self.key)
        self.written = torch.maximum(self.written, injury.float())
