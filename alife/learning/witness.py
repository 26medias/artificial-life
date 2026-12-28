"""Train a binary action on its own realized consequence after passive observation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.habitats.witness import DEFAULT, OBSERVER, build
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


FIT = Fit()
REPORT = 50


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
    scenarios = Windows(simulation, fit.worlds, scene.steps, seed)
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
