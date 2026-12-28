"""Use learned keys for recognition and receptor geometry for motor control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from alife.core import Controller, Decision, select
from alife.neural.memory import Episodes
from alife.neural.regulation import Regulator, reservoirs
from alife.neural.sites import categorical
from alife.spatial import circle


@dataclass(frozen=True)
class Mobility:
    rays: int = 64
    sites: int = 8
    memories: int = 8
    working: int = 24
    pools: int = 4
    modular: ClassVar[bool] = True

    def __post_init__(self):
        if (
            min(self.rays, self.sites) < 3
            or min(self.memories, self.working) < 1
            or self.pools < 2
        ):
            raise ValueError(
                "Use two circular arrays, private memory and at least two concentrations"
            )


def orient(values, directions):
    """First moment of the measured intensity over the whole receptor ring.

    Removing the mean cancels a constant background. A nearly constant
    image gives little directional input. No winning site is selected.
    """
    intensity = values.norm(dim=-1)
    contrast = intensity - intensity.mean(-1, keepdim=True)
    moment = contrast @ directions / directions.shape[0]
    return F.normalize(moment, dim=-1, eps=1e-4), intensity.amax(-1)


def motor_basis(bearing, motors):
    """Relative-angle harmonics with no directional preference at zero input."""
    radial = bearing @ motors.T
    sideways = bearing[..., 0:1] * motors[:, 1] - bearing[..., 1:2] * motors[:, 0]
    return torch.stack(
        (
            torch.ones_like(radial),
            radial,
            sideways,
            radial.square() - sideways.square(),
            2 * radial * sideways,
        ),
        -2,
    )


class MemoryMotor(Controller):
    """Move from direction, recalled consequences, interoception and private state.

    Sensory modules can supply different keys for writing and querying.
    Neither key is visible to the learned motor or its regulator.
    """

    def __init__(self, keys, spec: Mobility = Mobility(), *, greedy=False):
        super().__init__()
        self.spec = spec
        self.greedy = greedy
        self.sites = {"light": spec.rays, "odor": spec.sites}
        for name, n in self.sites.items():
            self.register_buffer(name + "_directions", circle(n), persistent=False)
        self.register_buffer("motors", circle(8), persistent=False)
        self.store = Episodes(keys, 1, spec.memories, scale=8.0, recency=0.0)
        frame = 9
        h = spec.working
        self.regulator = Regulator(frame, h, reservoirs(spec.pools), frames=3, period=2)
        self.cell = nn.GRUCell(frame + spec.pools, h)
        width = h + spec.pools + frame
        self.decoder = nn.Sequential(nn.Linear(width, h), nn.Tanh(), nn.Linear(h, 6))
        self.critic = nn.Sequential(nn.Linear(width, h), nn.Tanh(), nn.Linear(h, 1))

    def initial(self, layout, genes):
        return {
            **self.store.initial(layout),
            **self.regulator.initial(layout),
            "prior_key": layout.zeros(self.store.keys),
            "measured": layout.zeros(dtype=torch.bool),
            "previous": layout.zeros(2),
            "working": layout.zeros(self.spec.working),
        }

    def addresses(self, obs, memory):
        """Return sensory state, key to store, key to query, bearing and level."""
        raise NotImplementedError

    def step(
        self, obs, memory, genes, *, draw=None, forced=None, intervention="intact"
    ):
        if intervention not in (
            "intact",
            "no_recall",
            "clear_records",
            "no_regulation",
            "no_direction",
        ):
            raise ValueError("Unsupported recall intervention")
        state, key, query, direction, level = self.addresses(obs, memory)
        feedback = obs["feedback"]
        contacted = feedback.sum(-1) > 0
        effect = (feedback[..., 0] - feedback[..., 1]).clamp(-1, 1)
        records = self.store.write(
            memory,
            memory["prior_key"],
            effect.unsqueeze(-1),
            contacted & memory["measured"],
        )
        if intervention == "clear_records":
            # This also removes a pending association from the last decision.
            records = {k: torch.zeros_like(v) for k, v in records.items()}
        measured = level > 0
        recall = self.store(query.unsqueeze(-2), records).squeeze(-2)
        recall = select(measured, recall)
        if intervention == "no_recall":
            recall = torch.zeros_like(recall)
        if intervention == "no_direction":
            direction = torch.zeros_like(direction)
        state.update(records)
        state.update(prior_key=key, measured=measured, previous=direction)
        previous = memory["previous"]
        speed = obs["velocity"].norm(dim=-1) / 0.1
        # No component of the actor or regulator sees the encoder identity,
        # the key vector, the generator's material index or the simulator clock.
        frame = torch.cat(
            (
                recall,
                feedback,
                torch.stack(
                    (
                        speed,
                        obs["fatigue"],
                        level.tanh(),
                        (previous * direction).sum(-1),
                        (obs["velocity"] * direction).sum(-1) / 0.1,
                    ),
                    -1,
                ),
            ),
            -1,
        )
        reg = self.regulator(frame, memory)
        if intervention == "no_regulation":
            reg["pool"] = torch.zeros_like(reg["pool"])
            reg["drive"] = torch.zeros_like(reg["drive"])
        state.update(reg)
        features = torch.cat((frame, reg["pool"]), -1)
        h = memory["working"]
        work = self.cell(features.flatten(0, 1), h.flatten(0, 1)).view_as(h)
        state["working"] = work
        features = torch.cat((features, work), -1)
        command = self.decoder(features)
        go = (command[..., 1:, None] * motor_basis(direction, self.motors)).sum(-2)
        logits = torch.cat((command[..., :1], go), -1)
        logp = logits.log_softmax(-1)
        if forced is not None:
            choice = forced
        elif draw is None:
            choice = logits.argmax(-1)
        else:
            choice = categorical(logp.exp(), draw)
        signals = {
            "logits": logits,
            "log_prob": logp.gather(-1, choice.unsqueeze(-1)).squeeze(-1),
            "value": self.critic(features).squeeze(-1),
            "entropy": -(logp * logp.exp()).sum(-1),
            "levels": reg["pool"],
            "secretion": reg["drive"],
            "updated": memory["phase"] == 0,
            "direction": direction,
            "recall": recall,
            # The frozen decoders are unused in the policy optimization.
            "reconstruction": torch.zeros_like(level),
        }
        return Decision({"motor": choice}, state, signals)

    def forward(self, observations, memory, genes, rng):
        template = observations["feedback"]
        draw = (
            None
            if self.greedy
            else rng.uniform(*template.shape[:2], dtype=template.dtype)
        )
        return self.step(observations, memory, genes, draw=draw)


class RecallNavigator(MemoryMotor):
    """Learn locomotion without knowing the coordinates of the private keys.

    Only match strength and recalled consequences leave the episodic store.
    At contact the writer associates feedback with the last measured scene.
    On switching arrays, discard the inactive array's partial history.
    """

    def __init__(self, codec, spec: Mobility = Mobility(), *, greedy=False):
        super().__init__(codec.spec.keys, spec, greedy=greedy)
        self.codec = codec.requires_grad_(False)
        if set(codec) != {"light", "odor"}:
            raise ValueError("Supply the two independent array encoders")
        # This observer intervention is a common coordinate change for
        # writing and reading odors. Default identity throughout training.
        self.register_buffer("odor_axes", torch.ones(codec.spec.keys), persistent=False)

    def initial(self, layout, genes):
        state = super().initial(layout, genes)
        for name, n in self.sites.items():
            state["frames_" + name] = layout.zeros(
                self.codec.spec.frames - 1, n, self.codec[name].channels
            )
        return state

    def perceive(self, obs, memory):
        names = self.sites.keys() & obs.keys()
        if len(names) != 1:
            raise ValueError("Supply a single external receptor array")
        name = next(iter(names))
        x = obs[name]
        old = memory["frames_" + name]
        if x.shape != (*old.shape[:-3], *old.shape[-2:]):
            raise ValueError("Receptor count or band width changed within a body")
        frames = torch.cat((old, x.unsqueeze(-3)), -3)
        state = {}
        for k in self.sites:
            field = "frames_" + k
            state[field] = (
                frames[..., 1:, :, :] if k == name else torch.zeros_like(memory[field])
            )
        key = self.codec[name](frames)
        if name == "odor":
            key = key * self.odor_axes
        direction, level = orient(x, getattr(self, name + "_directions"))
        return state, key, direction, level

    def addresses(self, obs, memory):
        state, key, direction, level = self.perceive(obs, memory)
        return state, key, key, direction, level
