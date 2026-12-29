"""Repeat actor training with only the two nearest sources at birth."""

from dataclasses import replace
from functools import partial
from pathlib import Path

from alife.experiments import odometry as prior
from alife.habitats import tiles

OUT = Path("runs/homing/policies")
POLICIES = Path("results/homing/policies")
SEEDS = prior.SEEDS
HABITAT = partial(tiles.build, fixed_at_birth=True)


def settings(seed, root, fit):
    return {**prior.settings(seed, root, fit), "supply": "nearest_at_birth"}


FITS = replace(
    prior.FITS,
    out=OUT,
    policies=POLICIES,
    settings=settings,
    learn=partial(prior.learn.train, habitat=HABITAT),
)
train, validate, read, study = FITS.train, FITS.validate, FITS.read, FITS.study

if __name__ == "__main__":
    FITS.main(__doc__)
