"""Train a binary action on its own realized consequence after passive observation."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.habitats.witness import DEFAULT, OBSERVER, build
from alife.learning.branches import PairedWindows
from alife.learning.optimization import fit_batches
from alife.learning.populations import PopulationTrainer
from alife.learning.windows import Windows


@dataclass(frozen=True)
class Fit:
    batches: int = 1500
    worlds: int = 256
    lr: float = 0.003
    max_norm: float = 1.0
    entropy: float = 0.01
    reconstruction: float = 0.1
    paired: bool = False

    def __post_init__(self):
        if self.paired and (self.worlds % 2 or self.worlds < 2):
            raise ValueError("Expected a whole number of paired lives")


FIT = Fit()
PAIRED = replace(FIT, paired=True)
REPORT = 50


def reverse_injury(initial):
    fields = initial.fields
    return replace(initial, fields={**fields, "harm": ~fields["harm"]})


def schedule(simulation, seed, scene, fit):
    if fit.paired:
        return PairedWindows(
            Windows(simulation, fit.worlds // 2, scene.steps, seed), reverse_injury
        )
    return Windows(simulation, fit.worlds, scene.steps, seed)


def objective(lives, fit):
    # Only the final action can cause contact. Use the consequence actually
    # received. A refused offer gives zero policy-gradient feedback.
    received = lives.events["net"][-1].detach()
    advantage = received - lives.signals["value"][-1].detach()
    policy = -(lives.signals["log_prob"][-1] * advantage).mean()
    entropy = lives.signals["entropy"][-1].mean()
    reconstruction = lives.signals["reconstruction"].mean()
    loss = policy - fit.entropy * entropy + fit.reconstruction * reconstruction
    return loss, {
        "policy": policy.detach(),
        "entropy": entropy.detach(),
        "error": reconstruction.detach(),
        "net": received.mean(),
        "gain": received.gt(0).float().mean(),
        "damage": received.lt(0).float().mean(),
        "open": lives.events["absorption"][-1].float().mean(),
    }


def train(
    brain, seed, *, scene=DEFAULT, fit=FIT, device="cpu", graph=False, callback=None
):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("Captured training needs a CUDA host")
    simulation = build(brain, scene).to(device)
    scenarios = schedule(simulation, seed, scene, fit)
    trainer = PopulationTrainer(
        simulation,
        OBSERVER,
        fit,
        lambda lives: objective(lives, fit),
        signals=("log_prob", "entropy", "reconstruction"),
        events=("net", "absorption"),
        graph=graph,
    )
    return fit_batches(trainer, scenarios, every=REPORT, callback=callback)
