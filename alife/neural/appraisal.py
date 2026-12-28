"""Private estimates of context alongside associative memory of individual contacts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from alife.core import Controller, Decision
from alife.neural.encoding import PointCodec
from alife.neural.memory import Associations
from alife.neural.regulation import Kinetics, Regulator
from alife.neural.sites import at_site, categorical

MODES = ("latent", "grounded", "decoded", "fixed", "immediate")


@dataclass(frozen=True)
class AppraisalSpec:
    channels: int = 6
    latent: int = 10
    hidden: int = 20
    entries: int = 4
    frames: int = 3
    retention: float = 0.65
    uptake: float = 0.7
    inhibition: float = 0.15

    def __post_init__(self):
        if min(self.channels, self.latent, self.hidden, self.entries, self.frames) < 1:
            raise ValueError("Expected positive sensing and memory dimensions")


def kinetics(spec, immediate):
    off = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    return Kinetics(
        torch.full((2,), 0.0 if immediate else float(spec.retention)),
        torch.full((2,), 1.0 if immediate else float(spec.uptake)),
        off * (0.0 if immediate else spec.inhibition),
    )


class Appraisal(Controller):
    """Current receptor image, private recall and two regulated signals.

    Site scores are permutation equivariant. Refusal competes with every
    local intake at a fixed logit of zero. No position has a fixed valence.
    Only accepted contacts enter memory. No global cue reaches the brain.
    An optional address encoder maps the same local readings to separate keys
    for the associative store. It must preserve the embedding width.
    Optional private body readings enter the regulator's recent history.
    Only its two concentrations reach the motor alongside the site cues.
    """

    def __init__(
        self,
        spec=AppraisalSpec(),
        mode="latent",
        *,
        greedy=False,
        address_encoder=None,
        internal=0,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown regulation mode")
        if type(internal) is not int or internal < 0:
            raise ValueError("Use a nonnegative number of internal measurements")
        self.internal = internal
        self.spec, self.mode, self.greedy = spec, mode, greedy
        z, h = spec.latent, spec.hidden
        self.codec = PointCodec(spec.channels, z, h)
        self.address_encoder = address_encoder
        self.book = Associations(z, 2, spec.entries, match=0.88, scale=32)
        self.regulator = Regulator(
            2 * z + 3 + internal,
            h,
            kinetics(spec, mode == "immediate"),
            frames=spec.frames,
            period=1,
        )
        self.local = nn.Sequential(nn.Linear(z + 5, h), nn.Tanh())
        self.intake = nn.Linear(h, 1)
        self.critic = nn.Sequential(nn.Linear(h + 2, h), nn.Tanh(), nn.Linear(h, 1))
        self.readout = nn.Linear(2, 2)

    def initial(self, layout, genes):
        return {
            **self.book.initial(layout),
            **self.regulator.initial(layout),
            "previous": layout.zeros(self.spec.latent),
            **(
                {"previous_key": layout.zeros(self.spec.latent)}
                if self.address_encoder is not None
                else {}
            ),
            "familiar": layout.zeros(1),
        }

    def decide(self, z, recall, pool):
        context = pool.unsqueeze(-2).expand(*z.shape[:-1], 2)
        features = self.local(torch.cat([z, recall, context], -1))
        preference = self.intake(features).squeeze(-1)
        logits = torch.cat([torch.zeros_like(preference[..., :1]), preference], -1)
        value = self.critic(torch.cat([features.mean(-2), pool], -1)).squeeze(-1)
        return logits, value

    def step(
        self,
        obs,
        memory,
        *,
        draw=None,
        forced=None,
        levels=None,
        block_recall=False,
        address_shift=None,
        motor_bias=None,
    ):
        x = obs["sites"]
        feedback = obs["feedback"]
        z = self.codec.encode(x)
        frame = torch.cat(
            [z.mean(-2), memory["previous"], feedback, memory["familiar"]], -1
        )
        if self.internal:
            reading = obs.get("internal")
            if reading is None or reading.shape != (*frame.shape[:-1], self.internal):
                raise ValueError("Supply the body's internal measurements")
            # Internal readings reach the motor only through regulation.
            frame = torch.cat((frame, reading), -1)
        reg = self.regulator(frame, memory)
        if self.mode == "fixed":
            reg["drive"] = torch.zeros_like(reg["drive"])
            reg["pool"] = torch.full_like(reg["pool"], 0.5)
        if levels is not None:
            if levels.shape != reg["pool"].shape:
                raise ValueError("Expected one concentration per organism and channel")
            reg["pool"] = levels
        pool = reg["pool"]
        if self.address_encoder is None:
            if address_shift is not None:
                raise ValueError("Per-body shifts require separate memory addresses")
            keys, last_key = z, memory["previous"]
        else:
            keys, last_key = self.address_encoder(x), memory["previous_key"]
            if keys.shape != z.shape:
                raise ValueError("Memory keys must match the site embedding shape")
            if address_shift is not None:
                if address_shift.shape != last_key.shape:
                    raise ValueError("Expected one address shift per body")
                keys = keys + address_shift.unsqueeze(-2)
        book = self.book.write(
            memory,
            F.normalize(last_key, dim=-1, eps=1e-6),
            feedback,
            feedback.sum(-1) > 0,
        )
        recall = self.book(F.normalize(keys, dim=-1, eps=1e-6), book)
        if block_recall:
            recall = torch.zeros_like(recall)
        logits, value = self.decide(z, recall, pool)
        if motor_bias is not None:
            if motor_bias.shape != logits.shape:
                raise ValueError(
                    "Supply one motor adjustment per action including rest"
                )
            logits = logits + motor_bias
        logp = logits.log_softmax(-1)
        probability = logp.exp()
        if forced is not None:
            choice = forced
        elif draw is None:
            choice = logits.argmax(-1)
        else:
            choice = categorical(probability, draw)
        site = (choice - 1).clamp_min(0)
        selected = choice.ne(0).unsqueeze(-1)
        state = {
            **book,
            **reg,
            "previous": at_site(z, site) * selected,
            "familiar": at_site(recall[..., -1:], site) * selected,
        }
        if self.address_encoder is not None:
            state["previous_key"] = at_site(keys, site) * selected
        prediction = pool if self.mode != "decoded" else self.readout(pool).sigmoid()
        signals = {
            "probability": probability,
            "logp": logp.gather(-1, choice[..., None]).squeeze(-1),
            "value": value,
            "entropy": -(probability * logp).sum(-1),
            "drive": reg["drive"],
            "levels": pool,
            "forecast": prediction,
            "recall": recall,
            "reconstruction": (self.codec.decode(z) - x).square().mean((-2, -1)),
        }
        return Decision({"intake": choice}, state, signals)

    def forward(self, observations, memory, genes, rng):
        x = observations["sites"]
        draw = None if self.greedy else rng.uniform(*x.shape[:2], dtype=x.dtype)
        return self.step(observations, memory, draw=draw)
