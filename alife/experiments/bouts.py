"""Learn a preference between fixed steering networks from personal intake."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch

from alife.core import Engine, Organism
from alife.experiments import abrasion as a
from alife.experiments.archive import load
from alife.experiments.collective import CohortGenome
from alife.habitats.abrasion import Abrasion
from alife.habitats.grazing import SurfaceArray
from alife.habitats.pursuit import HeadingBody
from alife.neural.reinforcement import TraceRates
from alife.neural.repertoire import Repertoire, RepertoireGenome

SOURCE = Path("results/abrasion/policies")
GROUP = Abrasion.name


@dataclass(frozen=True)
class Settings:
    duration: int = 32
    unit: float = 0.03
    rates: TraceRates = TraceRates(
        actor=0.8, critic=0.4, discount=0.0, trace=0.0, retention=0.96
    )


class FedBody(HeadingBody):
    def develop(self, layout, placement, genes, rng):
        return {
            **super().develop(layout, placement, genes, rng),
            "intake": layout.zeros(),
        }


class Feedback(Abrasion):
    """Keep the immediately preceding intake as an internal body reading."""

    def forward(self, state, intents, rng):
        result = super().forward(state, intents, rng)
        out = result.groups[self.name]
        moved = {**out.body, "intake": out.events["received"]}
        return replace(result, groups={self.name: replace(out, body=moved)})


class Senses(SurfaceArray):
    def forward(self, state, group, rng):
        return {
            **super().forward(state, group, rng),
            "intake": state.groups[group].body["intake"],
        }


class Motors(CohortGenome):
    def __init__(self, bank):
        super().__init__(bank.flatten(1))
        self.k = bank.shape[1]

    def founders(self, layout, rng):
        w = super().founders(layout, rng)["steering"]
        return {"steering": w.unflatten(-1, (self.k, -1))}


def bank(seed, root=SOURCE):
    return torch.stack(
        [
            a.validate(load(root / f"{key}-{seed}.json"), seed, key)
            for key in ("rough", "smooth")
        ]
    )


def build(
    weights,
    track,
    *,
    cfg=Settings(),
    learn=True,
    replicas=None,
    selector=None,
    selector_genome=None,
):
    """Each row of the bank contains one paired set of motor weights."""
    motor = a.policy(track)
    if (
        weights.ndim != 3
        or weights.shape[1:] != (2, motor.dimensions)
        or weights.dtype != torch.float32
    ):
        raise ValueError("Supply pairs of complete steering networks")
    controller = Repertoire(
        motor,
        2,
        "intake",
        duration=cfg.duration,
        unit=cfg.unit,
        rates=cfg.rates if selector is None else None,
        learn=learn,
        selector=selector,
    )
    bank = Motors(weights)
    if bool(controller.gene_shapes) != (selector_genome is not None):
        raise ValueError("Supply a selector genome for an inherited rule")
    if selector_genome is not None:
        bank = RepertoireGenome(bank, selector_genome)
    organism = Organism(1, Senses(track, a.GROUND), controller, FedBody(track), bank)
    return Engine(
        Feedback(track, a.GROUND, a.COVER, replicas=replicas), {GROUP: organism}
    ).to(weights.device)
