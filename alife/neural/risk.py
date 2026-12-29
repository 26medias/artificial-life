"""Learn how bodily signals change the value of a remembered visual contact."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from alife.core import Controller, Decision
from alife.neural.encoding import AttentionPool
from alife.neural.memory import Associations
from alife.neural.navigation import harmonics
from alife.neural.regulation import Kinetics, Regulator, reservoirs
from alife.neural.sites import categorical
from alife.spatial import circle

MODES = ("buffered", "instant", "unfelt")
INTERVENTIONS = (
    "intact",
    "no_recall",
    "no_motor_recall",
    "no_gland_recall",
    "no_need",
    "no_motion",
    "no_vision",
    "no_regulation",
)


@dataclass(frozen=True)
class RiskSpec:
    rays: int = 64
    turns: int = 8
    entries: int = 8
    hidden: int = 24
    pools: int = 4
    frames: int = 3

    def __post_init__(self):
        if (
            any(type(x) is not int or x < 1 for x in vars(self).values())
            or self.pools < 2
        ):
            raise ValueError("Use positive dimensions and at least two channels")


class AppraisedMotion(Controller):
    """Optical bearings and contact memory have two routes to action.

    The actor sees local sensory features and recall directly. Its other
    input is the endocrine state. Only that second route receives internal
    reserve readings. Keep the two memory routes separately interruptible.
    """

    def __init__(
        self,
        eye,
        spec=RiskSpec(),
        *,
        mode="buffered",
        greedy=False,
        intervention="intact",
    ):
        super().__init__()
        if mode not in MODES or intervention not in INTERVENTIONS:
            raise ValueError("Unknown regulator mode or intervention")
        self.eye = eye.requires_grad_(False)
        self.spec, self.mode = spec, mode
        self.greedy, self.intervention = greedy, intervention
        h, c = spec.hidden, spec.pools
        self.book = Associations(
            eye.spec.channels, 2, spec.entries, match=0.90, scale=32
        )
        width = eye.spec.latent + eye.spec.horizon + 3
        self.features = nn.Sequential(nn.Linear(width, h), nn.Tanh())
        self.attend = AttentionPool(h, c, h)
        law = (
            Kinetics(torch.zeros(c), torch.ones(c))
            if mode == "instant"
            else reservoirs(c)
        )
        self.regulator = Regulator(h + 4, h, law, frames=spec.frames, period=1)
        self.steer = nn.Sequential(nn.Linear(h + c, h), nn.Tanh(), nn.Linear(h, 6))
        self.rest = nn.Linear(c, 1)
        self.value = nn.Sequential(nn.Linear(c + h, h), nn.Tanh(), nn.Linear(h, 1))
        basis = harmonics(circle(spec.rays), circle(spec.turns))
        self.register_buffer("basis", basis.flatten(0, 1), persistent=False)

    def initial(self, layout, genes):
        return {
            **self.book.initial(layout),
            **self.regulator.initial(layout),
            "panoramas": layout.zeros(
                self.eye.spec.frames - 1, self.spec.rays, self.eye.spec.channels
            ),
        }

    def perceive(self, obs, memory, *, intervention="intact"):
        image = obs["spectrum"]
        old = memory["panoramas"]
        if image.shape != old.shape[:-3] + old.shape[-2:]:
            raise ValueError("Panorama and optical history must match")
        if intervention == "no_vision":
            old, image = torch.zeros_like(old), torch.zeros_like(image)
        clip = torch.cat((old, image.unsqueeze(-3)), -3)
        recent = clip[..., 1:, :, :].contiguous()
        if intervention == "no_motion":
            clip = image.unsqueeze(-3).expand_as(clip)
        z = self.eye.encode(clip)
        vision = torch.cat(((z / 2).tanh(), (self.eye.contact(z) / 6).tanh()), -1)
        touch = obs["feedback"]
        records = self.book.write(
            memory,
            F.normalize(obs["last_touch"], dim=-1, eps=1e-6),
            touch,
            touch.sum(-1) > 0,
        )
        recall = self.book(F.normalize(image, dim=-1, eps=1e-6), records)
        present = image.square().sum(-1) > 0
        return vision, present, recall, {**records, "panoramas": recent}

    def readout(self, local, present, levels):
        broadcast = levels.unsqueeze(-2).expand(*local.shape[:-1], levels.shape[-1])
        score = self.steer(torch.cat((local, broadcast), -1))
        priority = score[..., 0].masked_fill(~present, torch.finfo(score.dtype).min)
        attention = priority.softmax(-1) * present
        motion = (score[..., 1:] * attention.unsqueeze(-1)).flatten(-2) @ self.basis
        return torch.cat((self.rest(levels), motion), -1), attention

    def step(
        self,
        obs,
        memory,
        *,
        draw=None,
        forced=None,
        intervention="intact",
        levels=None,
        association_offset=None,
    ):
        if intervention not in INTERVENTIONS:
            raise ValueError("Unknown intervention")
        vision, present, recall, state = self.perceive(
            obs, memory, intervention=intervention
        )
        if intervention == "no_recall":
            recall = torch.zeros_like(recall)
        # An optional local input can act alongside an individual's own
        # experience. It never becomes part of the stored contact record.
        bias = association_offset
        if bias is not None and bias.shape != recall.shape:
            raise ValueError("Supply an offset at every association input")
        if intervention == "no_vision":
            bias = None
        combined = recall if bias is None else recall + bias
        local = self.features(torch.cat((vision, combined), -1))
        gland, motor = local, local
        if intervention in ("no_gland_recall", "no_motor_recall"):
            base = torch.zeros_like(recall) if bias is None else bias
            blind = self.features(torch.cat((vision, base), -1))
            if intervention == "no_gland_recall":
                gland = blind
            else:
                motor = blind
        summary, gland_attention = self.attend(gland, memory["pool"], present=present)
        reading = obs["internal"]
        if self.mode == "unfelt" or intervention == "no_need":
            reading = torch.full_like(reading, 0.5)
        frame = torch.cat((summary, obs["feedback"], reading), -1)
        reg = self.regulator(frame, memory)
        if levels is not None:
            if levels.shape != reg["pool"].shape:
                raise ValueError("Supply one vector of concentrations per body")
            reg["pool"] = levels
        if intervention == "no_regulation":
            reg["pool"] = torch.zeros_like(reg["pool"])
        pool = reg["pool"]
        logits, attention = self.readout(motor, present, pool)
        logp = logits.log_softmax(-1)
        if forced is not None:
            action = forced
        elif draw is None:
            action = logits.argmax(-1)
        else:
            action = categorical(logp.exp(), draw)
        return Decision(
            {"motor": action},
            {**state, **reg},
            {
                "levels": pool,
                "drive": reg["drive"],
                "attention": attention,
                "gland_attention": gland_attention,
                "recall": recall,
                "logits": logits,
                "log_prob": logp.gather(-1, action.unsqueeze(-1)).squeeze(-1),
                "value": self.value(torch.cat((pool, summary), -1)).squeeze(-1),
                "entropy": -(logp.exp() * logp).sum(-1),
            },
        )

    def forward(self, observations, memory, genes, rng):
        feedback = observations["feedback"]
        draw = (
            None
            if self.greedy
            else rng.uniform(*feedback.shape[:2], dtype=feedback.dtype)
        )
        return self.step(
            observations, memory, draw=draw, intervention=self.intervention
        )
