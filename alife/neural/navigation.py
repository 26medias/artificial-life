"""A shared ray encoder and private, multi-rate control of physical movement."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn

from alife.core import Controller, Decision, Layout, select
from alife.spatial import circle

from .encoding import AttentionPool, PointCodec
from .memory import Associations, PlasticMap
from .regulation import Regulator, reservoirs
from .sites import categorical

INTERVENTIONS = frozenset(
    {
        "intact",
        "reset",
        "no_recall",
        "no_plasticity",
        "no_binding",
        "no_working",
        "no_regulation",
        "no_motion",
        "no_spectrum",
        "no_feedback",
        "misaligned",
        "no_vision",
    }
)


@dataclass(frozen=True)
class Navigation:
    channels: int = 6
    rays: int = 32
    latent: int = 8
    keys: int = 12
    local: int = 24
    working: int = 24
    hidden: int = 24
    stores: int = 8
    pools: int = 4
    modular: bool = True

    def __post_init__(self):
        if (
            min(
                self.channels,
                self.rays,
                self.latent,
                self.keys,
                self.local,
                self.working,
                self.hidden,
                self.stores,
            )
            < 1
            or self.pools < 2
        ):
            raise ValueError("Invalid navigation architecture")


def harmonics(rays, motors):
    """A steerable motor readout defined in relative angle, with no target labels."""
    dot = rays @ motors.T
    cross = rays[:, 0:1] * motors[:, 1] - rays[:, 1:2] * motors[:, 0]
    return torch.stack(
        [torch.ones_like(dot), dot, cross, 2 * dot.square() - 1, 2 * dot * cross], 1
    )


class Navigator(Controller):
    """One policy operates on the whole visibility image of one body.

    Learned per-ray coefficients mix circular harmonics over all headings.
    Reflection, attraction, repulsion, lateral turning and uniform propulsion
    can be represented. No coefficient or sign is fixed for any stimulus.
    """

    def __init__(self, spec: Navigation, *, greedy=False, intervention="intact"):
        super().__init__()
        self.spec = spec
        self.greedy = greedy
        self.intervention = intervention
        k, d, h = spec.keys, spec.local, spec.working
        c = spec.pools if spec.modular else 0
        rays = circle(spec.rays)
        self.register_buffer("rays", rays, persistent=False)
        self.register_buffer(
            "motor_basis", harmonics(rays, circle(8)).flatten(0, 1), persistent=False
        )
        self.codec = PointCodec(spec.channels + 4, spec.latent, 16)
        self.signature = nn.Linear(spec.channels, k, bias=False)
        self.local = nn.Sequential(
            nn.Linear(spec.latent + k + (5 if spec.modular else 0), d), nn.Tanh()
        )
        self.pool = AttentionPool(d, h + c, d)
        # Two sensed outcome channels, speed and fatigue.
        frame = d + k + 4
        if spec.modular:
            self.memory = Associations(k, 2, spec.stores, match=0.9, scale=24)
            self.plastic = PlasticMap(k, 2, h + c, retention=0.998)
            self.regulator = Regulator(frame, 16, reservoirs(c), frames=3, period=2)
        self.cell = nn.GRUCell(frame + c, h)
        self.query = nn.Linear(h, d)
        self.decoder = nn.Sequential(
            nn.Linear(2 * d + h + c, spec.hidden), nn.Tanh(), nn.Linear(spec.hidden, 5)
        )
        self.stop = nn.Linear(h + c, 1)
        self.value = nn.Sequential(
            nn.Linear(h + d + c, 24), nn.Tanh(), nn.Linear(24, 1)
        )

    def initial(self, layout, genes):
        state = {"working": layout.zeros(self.spec.working)}
        if self.spec.modular:
            state.update(self.memory.initial(layout))
            state.update(self.regulator.initial(layout))
            state["weights"] = self.plastic.initial(layout)
        return state

    def key(self, x):
        return F.normalize(self.signature(x).tanh(), dim=-1, eps=1e-6)

    def visual(self, obs, intervention):
        present = obs["present"]
        if intervention == "no_vision":
            present = torch.zeros_like(present)
        spectrum = obs["spectrum"]
        if intervention == "no_spectrum":
            spectrum = torch.zeros_like(spectrum)
        motion = obs["motion"] / 0.2
        if intervention == "no_motion":
            motion = torch.zeros_like(motion)
        radial = (motion * self.rays).sum(-1)
        lateral = motion[..., 1] * self.rays[:, 0] - motion[..., 0] * self.rays[:, 1]
        image = torch.cat(
            [
                spectrum,
                torch.stack(
                    [obs["proximity"], radial, lateral, present.to(spectrum.dtype)], -1
                ),
            ],
            -1,
        )
        image = image * present.unsqueeze(-1)
        latent = self.codec.encode(image)
        error = (self.codec.decode(latent) - image).square().mean(-1)
        reconstruction = (error * present).sum(-1) / present.sum(-1).clamp_min(1)
        return (
            present,
            latent,
            self.key(image[..., : self.spec.channels]),
            reconstruction,
        )

    def associate(
        self,
        memory,
        genes,
        effect,
        touched,
        *,
        signature,
        queries,
        contact,
        image,
        visible,
    ):
        """Update a private store and query it at every sensory bearing."""
        records = self.memory.write(memory, signature, effect, touched)
        if "memory_capacity" in genes:
            records = self.memory.limit(records, genes["memory_capacity"])
        return records, self.memory(queries, records)

    def step(
        self, obs, memory, genes, *, draw=None, intervention="intact", forced=None
    ):
        if intervention not in INTERVENTIONS:
            raise ValueError(f"Unknown sensory intervention {intervention!r}")
        effect = obs["feedback"]
        if intervention == "reset":
            memory = self.initial(
                Layout(*effect.shape[:2], effect.device, effect.dtype), genes
            )
        if intervention == "no_feedback":
            effect = torch.zeros_like(effect)
        touched = effect.sum(-1) > 0
        skin = obs["last_touch"]
        if intervention == "misaligned":
            skin = skin.roll(1, -1)
        signature = self.key(skin)
        h = memory["working"]
        if intervention == "no_working":
            h = torch.zeros_like(h)
        present, z, queries, reconstruction = self.visual(obs, intervention)
        signals = {"reconstruction": reconstruction}
        inputs = [z, queries]
        state = {}
        context = h
        if self.spec.modular:
            context = torch.cat((h, memory["pool"]), -1)
            visible = (
                present if intervention != "no_spectrum" else torch.zeros_like(present)
            )
            records, recall = self.associate(
                memory,
                genes,
                effect,
                touched,
                signature=signature,
                queries=queries,
                contact=skin,
                image=select(visible, obs["spectrum"]),
                visible=visible,
            )
            state.update(records)
            weights, rate = self.plastic.write(
                memory["weights"], signature, effect, context, touched
            )
            if intervention in ("no_recall", "no_binding"):
                recall = torch.zeros_like(recall)
            if intervention in ("no_plasticity", "no_binding"):
                weights = torch.zeros_like(weights)
            state["weights"] = weights
            estimate = self.plastic(queries, weights)
            inputs.extend([recall, estimate])
            signals.update(
                {"recall": recall, "estimate": estimate, "learning_rate": rate}
            )
        surfaces = self.local(torch.cat(inputs, -1))
        attention, weights = self.pool(surfaces, context, present=present)
        speed = obs["velocity"].norm(dim=-1, keepdim=True) / 0.1
        frame = torch.cat(
            [attention, signature, effect, speed, obs["fatigue"].unsqueeze(-1)], -1
        )
        inputs = [frame]
        pools = []
        if self.spec.modular:
            reg = self.regulator(frame, memory)
            if intervention == "no_regulation":
                reg["pool"] = torch.zeros_like(reg["pool"])
                reg["drive"] = torch.zeros_like(reg["drive"])
            state.update(reg)
            pools.append(reg["pool"])
            inputs.extend(pools)
            signals.update(
                {
                    "levels": reg["pool"],
                    "secretion": reg["drive"],
                    "updated": memory["phase"] == 0,
                }
            )
        h = self.cell(torch.cat(inputs, -1).flatten(0, 1), h.flatten(0, 1)).view_as(h)
        state["working"] = h
        recurrent = torch.cat([h, *pools], -1)
        global_input = recurrent.unsqueeze(-2).expand(*surfaces.shape[:-1], -1)
        coeff = self.decoder(
            torch.cat(
                [surfaces, self.query(h).unsqueeze(-2) * surfaces, global_input], -1
            )
        )
        motion = (coeff * weights[..., None]).flatten(-2) @ self.motor_basis
        logits = torch.cat([self.stop(recurrent), motion], -1)
        logp = logits.log_softmax(-1)
        if forced is not None:
            choice = forced
        elif draw is None:
            choice = logits.argmax(-1)
        else:
            choice = categorical(logp.exp(), draw)
        signals.update(
            {
                "attention": weights,
                "logits": logits,
                "log_prob": logp.gather(-1, choice.unsqueeze(-1)).squeeze(-1),
                "entropy": -(logp * logp.exp()).sum(-1),
                "value": self.value(torch.cat([recurrent, attention], -1)).squeeze(-1),
            }
        )
        return Decision({"motor": choice}, state, signals)

    def forward(self, observations, memory, genes, rng):
        x = observations["feedback"]
        draw = None if self.greedy else rng.uniform(*x.shape[:2], dtype=x.dtype)
        return self.step(
            observations, memory, genes, draw=draw, intervention=self.intervention
        )


def budget(spec):
    with torch.random.fork_rng(devices=[]):
        model = Navigator(spec)
    state = model.initial(Layout(1, 1, torch.device("cpu")), {})
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "private_bytes": sum(v.numel() * v.element_size() for v in state.values()),
    }


def recurrent_match(spec):
    target = budget(spec)["parameters"]
    options = (
        replace(spec, modular=False, working=h, hidden=d)
        for h in range(spec.working, spec.working + 20)
        for d in range(spec.hidden - 5, spec.hidden + 6)
        if d > 0
    )
    return min(
        options,
        key=lambda x: (
            abs(budget(x)["parameters"] - target),
            abs(x.hidden - spec.hidden),
        ),
    )
