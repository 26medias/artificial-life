"""Separate free feeding from the use of current need after matched histories."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.analysis import homing as h
from alife.analysis import sites
from alife.analysis.exploration import Design
from alife.analysis.measurements import decode, encode
from alife.habitats.wayfinding import SPACES

PLANE = SPACES["plane"]
ARMS = ("intact", "hide")
PROBES = {"opposite": 740000, "diagonal": 741000}


@dataclass(frozen=True)
class Assay:
    free: Design
    probes: dict
    independent: bool


def plan(seed, design, count, independent):
    return Assay(
        design,
        {
            shape: sites.cases(seed + offset, count, 2, shape)
            for shape, offset in PROBES.items()
        },
        independent,
    )


@torch.inference_mode()
def sample(actors, mixture, assay, cfg, device, *, capture=0):
    layout = {}
    lives = {
        key: h.paired_lives(
            brain, mixture, PLANE, cfg["birth"], layout, assay.free, device, capture
        )
        for key, brain in actors.items()
    }
    guided = {}
    for shape, trials in assay.probes.items():
        batch = sites.Batch(trials, device)
        guided[shape] = {}
        for key, brain in actors.items():
            if key == "uniform":
                continue
            memory = batch.prepare(brain)
            for arm in ARMS:
                commands = batch.free(brain, memory, hide=arm == "hide")
                guided[shape][f"{key}.{arm}"] = encode(commands.cpu())
    return {"layout": layout, "lives": lives, "guided": guided}


def feeding(row, layout, design, *, uniform):
    if set(row) != set(h.SUPPLY):
        raise ValueError("Missing supply condition")
    histories, measures = {}, {}
    for supply, raw in row.items():
        motor = decode(raw["motor"], torch.Size([design.worlds, design.end])).T
        motor, meals, stores, *_ = h.tiles.reconstruct(
            motor, raw, supply, layout, PLANE
        )
        histories[supply] = (motor, meals)
        measures[supply] = h.measures(meals, stores, design)
    h.tiles.compare(*histories["repeated"], *histories["nearest"], uniform=uniform)
    return measures


def inspect(records, assay, *, families):
    keys = {f"{g}.{f}" for g in h.TRAINING for f in families}
    if (
        set(records) != {"layout", "lives", "guided"}
        or set(records["lives"]) != keys | {"uniform"}
        or set(records["guided"]) != set(assay.probes)
    ):
        raise ValueError("Missing policy or test")
    layout = h.w.board(records["layout"], PLANE, assay.free)
    values = {}
    for key, row in records["lives"].items():
        stats = feeding(row, layout, assay.free, uniform=key == "uniform")
        for supply, rates in stats.items():
            for name, x in rates.items():
                values[f"{supply}.{key}.{name}"] = x

    for shape, trials in assay.probes.items():
        archive = records["guided"][shape]
        if set(archive) != {f"{k}.{arm}" for k in keys for arm in ARMS}:
            raise ValueError("Incomplete guided control")
        for key, raw in archive.items():
            result = sites.check_commands(
                trials, raw, hide=key.endswith(".hide"), independent=assay.independent
            )
            for name, score in result.items():
                values[f"{shape}.{key}.{name}"] = torch.tensor(
                    [score], dtype=torch.float64
                )

    # Keep the full paired observations, including the development fit.
    for ground in h.TRAINING:
        for family in families:
            if family == "structured":
                continue
            for environment in (*h.SUPPLY, *assay.probes):
                metrics = (
                    ("late_reserve", "late_supplied", "found")
                    if environment in h.SUPPLY
                    else ("intact.score",)
                )
                for name in metrics:
                    prefix = f"{environment}.{ground}."
                    values[f"{prefix}structured-{family}.{name}"] = (
                        values[f"{prefix}structured.{name}"]
                        - values[f"{prefix}{family}.{name}"]
                    )
    return values
