"""Train control policies on fixed and repeating ground using matched experience."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from alife.experiments import homing
from alife.experiments.route_trials import ROOT
from alife.habitats import tiles
from alife.neural.comparators import SensorController, SensorPolicy
from alife.neural.odometry import MotionController

FAMILIES = ("lengths", "recurrent", "feedforward")
ALL = ("structured", *FAMILIES)
GROUNDS = ("fixed", "repeated")
OUT = Path("runs/comparators/policies")
POLICIES = Path("results/comparators/policies")
SEEDS = homing.SEEDS
COUNTS = {"structured": 6774, "lengths": 6774, "recurrent": 6752, "feedforward": 6773}


def create(seed, *, family):
    if family == "lengths":
        return homing.prior.create(seed)
    if family not in FAMILIES:
        raise ValueError("Unknown control policy")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        recur = family == "recurrent"
        return SensorPolicy(11, 4, 39 if recur else 72, recurrent=recur)


def controller(family):
    if family == "structured":
        return MotionController
    if family == "lengths":
        return partial(MotionController, condition="erase")
    if family in FAMILIES:
        return SensorController
    raise ValueError("Unknown policy")


def settings(seed, root, fit, *, family, ground):
    base = homing.prior.settings(seed, root, fit)
    architecture = (
        base["architecture"]
        if family == "lengths"
        else {
            "sensors": 11,
            "actions": 4,
            "hidden": 39 if family == "recurrent" else 72,
        }
    )
    return {
        **base,
        "family": family,
        "supply": ground,
        "parameters": COUNTS[family],
        "architecture": architecture,
    }


def trainer(family, ground):
    if ground not in GROUNDS or family not in FAMILIES:
        raise ValueError("Choose a baseline architecture and supply")
    name = f"{family}-{ground}"
    return replace(
        homing.prior.FITS,
        out=OUT / name,
        policies=POLICIES / name,
        create=partial(create, family=family),
        settings=partial(settings, family=family, ground=ground),
        learn=partial(
            homing.prior.learn.train,
            habitat=homing.HABITAT if ground == "fixed" else tiles.build,
            controller_type=controller(family),
        ),
    )


def study(*, out=OUT, seeds=SEEDS, families=FAMILIES, grounds=GROUNDS, **options):
    if any(
        not group or len(set(group)) != len(group) or set(group) - set(allowed)
        for group, allowed in ((seeds, SEEDS), (families, FAMILIES), (grounds, GROUNDS))
    ):
        raise ValueError("Require distinct paired starts and conditions")
    for seed in seeds:
        for family in families:
            for ground in grounds:
                name = f"{family}-{ground}"
                print("training", seed, name, flush=True)
                trainer(family, ground).study(out / name, seeds=[seed], **options)
                print("finished", seed, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--grounds", nargs="+", choices=GROUNDS, default=GROUNDS)
    op = parser.add_mutually_exclusive_group()
    for mode in ("audit", "reproduce", "resume"):
        op.add_argument("--" + mode, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
