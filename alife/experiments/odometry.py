"""Train command scores from two reserves, private traces and noisy motion."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from alife.experiments import routes
from alife.experiments.route_fitting import ActorFits
from alife.habitats.wayfinding import SPACES
from alife.learning import odometry as learn
from alife.neural.odometry import MotorScorer

OUT = Path("runs/odometry/policies")
POLICIES = Path("results/odometry/policies")
OFFSET = 20000
SEEDS = tuple(x + OFFSET for x in routes.SEEDS)
ARCH = {"width": 5, "channels": 2, "hidden": 48, "pools": 4, "frames": 3}


def create(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return MotorScorer(**ARCH)


def settings(seed, root, fit):
    if seed not in SEEDS:
        raise ValueError("Pair the motion learner with a frozen sensory fit")
    source = root / f"{seed - OFFSET}.json.gz"
    terrain = SPACES["plane"]
    return {
        "seed": seed,
        "encoder": hashlib.sha256(source.read_bytes()).hexdigest(),
        "fit": asdict(fit),
        "architecture": ARCH,
        "training_body": {**asdict(terrain), "shape": list(terrain.shape)},
        "motion_error": learn.NOISE,
    }


FITS = ActorFits(
    OUT,
    POLICIES,
    SEEDS,
    OFFSET,
    create,
    settings,
    learn.train,
    learn.FIT,
    learn.REPORT,
    ("reserve", "late", "supplied", "both"),
)
train, validate, read, study = FITS.train, FITS.validate, FITS.read, FITS.study

if __name__ == "__main__":
    FITS.main(__doc__)
