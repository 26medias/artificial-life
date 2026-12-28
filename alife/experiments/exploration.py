"""Train one regulator per frozen sensory encoder on a plane."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from alife.experiments import routes
from alife.experiments.route_fitting import ActorFits
from alife.learning import exploration as learn
from alife.neural.exploration import DEFAULT, ExplorationRate

OUT = Path("runs/exploration/policies")
POLICIES = Path("results/exploration/policies")
OFFSET = 10000
SEEDS = tuple(x + OFFSET for x in routes.SEEDS)
FEATURES = DEFAULT.width + 2 * DEFAULT.outcomes + 2
ARCH = {"features": FEATURES, "hidden": 24, "frames": 3, "pools": 4}


def create(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return ExplorationRate(**ARCH)


def settings(seed, root, fit):
    if seed not in SEEDS:
        raise ValueError("Use an exploration seed with a frozen sensory fit")
    source = root / f"{seed - OFFSET}.json.gz"
    return {
        "seed": seed,
        "encoder": hashlib.sha256(source.read_bytes()).hexdigest(),
        "spec": asdict(DEFAULT),
        "fit": asdict(fit),
        "architecture": ARCH,
        "maintenance": learn.MAINTENANCE,
        "training_body": "plane",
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
    ("reserve", "late", "supplied", "rate", "uniform", "departure"),
    check=lambda row: row["departure"] <= row["uniform"],
)
train, validate, read, study = FITS.train, FITS.validate, FITS.read, FITS.study

if __name__ == "__main__":
    FITS.main(__doc__)
