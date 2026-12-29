"""Fit a command scorer on disturbed continuous ground with a frozen encoder."""

import torch

from alife.habitats.wayfinding import GROUP, SPACES, build
from alife.learning.exploration import Fit
from alife.learning.optimization import fit_batches
from alife.learning.populations import PopulationTrainer
from alife.learning.windows import Windows
from alife.neural.odometry import MotionController

FIT = Fit(batches=600, worlds=192, steps=192, lr=0.003, unit=0.1)
REPORT = 20
NOISE = 0.02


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
    both = lives.events["absorbed"].bool().any(0).all(-1)
    report.update(
        reserve=lower.mean(),
        late=late.mean(),
        supplied=(late > 0).float().mean(),
        both=both.float().mean(),
    )
    return loss, report


def train(
    model,
    mixture,
    network,
    seed,
    *,
    fit=FIT,
    device="cpu",
    graph=False,
    callback=None,
    habitat=build,
    controller_type=MotionController,
):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("Captured training needs a CUDA host")
    space = SPACES["plane"]
    controller = controller_type(
        model.requires_grad_(False), network, space.actions, len(space.shape)
    )
    simulation = habitat(space, mixture, controller, motion_noise=NOISE).to(device)
    scenarios = Windows(simulation, fit.worlds, fit.steps, seed)
    trainer = PopulationTrainer(
        simulation,
        GROUP,
        fit,
        lambda lives: objective(lives, fit),
        events=("stores", "absorbed"),
        graph=graph,
    )
    return fit_batches(trainer, scenarios, every=REPORT, callback=callback)
