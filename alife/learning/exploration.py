"""Actor–critic training on movements of bodies with private route memories."""

from dataclasses import dataclass

import torch

from alife.habitats.routes import GROUP, SPACES, build
from alife.learning.optimization import fit_batches
from alife.learning.populations import PopulationTrainer
from alife.learning.windows import Windows
from alife.neural.exploration import ExploringRoutes


@dataclass(frozen=True)
class Fit:
    batches: int = 400
    worlds: int = 128
    steps: int = 160
    gamma: float = 0.98
    trace: float = 0.95
    lr: float = 0.004
    max_norm: float = 1.0
    entropy: float = 0.001
    value_weight: float = 0.25
    unit: float = 0.05


FIT = Fit()
MAINTENANCE = 1 / 16
REPORT = 20
SIGNALS = ("log_prob", "entropy", "value", "rate", "uniform", "departure")


def objective(lives, fit):
    lower = lives.events["stores"].amin(-1)
    loss, report = lives.loss(
        lower * fit.unit,
        entropy_weight=fit.entropy,
        value_weight=fit.value_weight,
        gamma=fit.gamma,
        trace=fit.trace,
    )
    late = lower[len(lower) // 2 :]
    report.update(
        reserve=lower.mean(), late=late.mean(), supplied=(late > 0).float().mean()
    )
    for key in ("rate", "uniform", "departure"):
        report[key] = lives.signals[key].detach().float().mean()
    return loss, report


def train(
    model,
    mixture,
    regulator,
    seed,
    *,
    fit=FIT,
    device="cpu",
    graph=False,
    callback=None,
):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("Captured training needs a CUDA host")
    space = SPACES["plane"]
    actor = ExploringRoutes(model.requires_grad_(False), space.actions, regulator)
    simulation = build(space, mixture, actor, maintenance=MAINTENANCE).to(device)
    scenarios = Windows(simulation, fit.worlds, fit.steps, seed)
    trainer = PopulationTrainer(
        simulation,
        GROUP,
        fit,
        lambda lives: objective(lives, fit),
        signals=SIGNALS,
        events=("stores",),
        graph=graph,
    )
    return fit_batches(trainer, scenarios, every=REPORT, callback=callback)
