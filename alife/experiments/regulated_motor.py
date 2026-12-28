"""Couple private motor reinforcement to neural secretion from recent experience."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from alife.core import Decision
from alife.experiments.motor_learning import IntakeLearner
from alife.neural.consolidation import RetentionGate


@dataclass(frozen=True)
class Regulation:
    kind: str = "leaky"
    latent: int = 6
    hidden: int = 16
    maximum_decay: float = 0.25


class RegulatedLearner(IntakeLearner):
    """A shared regulation pathway with private pools, policy weights and traces.

    A controller can influence action through retention only. The outer
    baseline is a variance reduction aid used only by the training objective.
    """

    width = 11

    def __init__(self, spec=Regulation()):
        super().__init__()
        self.spec = spec
        self.gate = RetentionGate(
            self.width,
            spec.latent,
            spec.hidden,
            spec.kind,
            maximum_decay=spec.maximum_decay,
        )
        self.baseline = nn.Sequential(
            nn.Linear(self.width + 2, spec.hidden), nn.Tanh(), nn.Linear(spec.hidden, 1)
        )

    def initial(self, layout, genes):
        return {**super().initial(layout, genes), **self.gate.initial(layout)}

    def step(
        self,
        obs,
        memory,
        draw,
        *,
        override=None,
        override_mask=None,
        training=False,
        block=None,
    ):
        local = obs["local"]
        reserve = obs["energy"]
        choices, features = self.features(local)
        previous = memory["previous"]
        if "allocation" in obs:
            previous = previous - obs["allocation"]
        delta = reserve - previous
        consequence = torch.where(memory["experienced"], delta / self.scale, 0.0)
        frame = torch.cat(
            (
                local[..., 0] / self.scale,
                consequence[..., None].clamp(-2, 2),
                memory["prediction"][..., None],
            ),
            -1,
        )
        if block is not None:
            parts = {
                "field": slice(0, 9),
                "change": slice(9, 10),
                "prediction": slice(10, 11),
                "all": slice(None),
            }
            if block not in parts:
                raise ValueError("Unrecognized sensory intervention")
            frame[..., parts[block]] = 0
        keep, internal, report = self.gate(
            frame,
            memory,
            override=override,
            override_mask=override_mask,
            reconstruct=training,
        )
        action, private, signals = self.policy(
            memory, choices, features, consequence, draw, retention=keep
        )
        state = {**private, **internal, "previous": reserve}
        if training:
            x = torch.cat((frame, internal["pool"]), -1).detach()
            probability = signals["probability"]
            selected = probability.gather(-1, action[..., None]).squeeze(-1)
            report.update(
                baseline=self.baseline(x).squeeze(-1),
                log_prob=selected.clamp_min(1e-12).log(),
                entropy=-(probability * probability.clamp_min(1e-12).log()).sum(-1),
            )
        return Decision({"motor": action}, state, {**signals, **report})

    def forward(self, obs, memory, genes, rng):
        energy = obs["energy"]
        draw = rng.uniform(*energy.shape, dtype=energy.dtype)
        return self.step(obs, memory, draw)
