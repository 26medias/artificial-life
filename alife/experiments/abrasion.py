"""Search on intake with rough and smooth mobile surfaces."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.core import Engine, Organism
from alife.experiments.archive import load, save
from alife.experiments.collective import CohortGenome, Search
from alife.experiments.selection import select_weights
from alife.habitats.abrasion import Abrasion, Track
from alife.habitats.grazing import Ground, SurfaceArray
from alife.habitats.pursuit import HeadingBody
from alife.neural.steering import AngularPolicy
from alife.spatial.cover import Cover

TRACK = Track()
GROUND = Ground(cells=24, span=0.2)
COVER = Cover()
SEARCH = Search(candidates=64, elite=10, steps=160, generations=48)
SEEDS = tuple(range(176101, 176109))
TRACKS = {"rough": TRACK, "smooth": replace(TRACK, roughness=0.0)}
COLUMNS = ("mean", "best", "sd", "scale")
FITS = Path("runs/abrasion")


def policy(track=TRACK, hidden=5):
    return AngularPolicy(track.rays, hidden, samples=2)


def build(
    weights,
    *,
    track=TRACK,
    ground=GROUND,
    cover=COVER,
    hidden=5,
    replicas=None,
    visible=True,
    contact=True,
    fixed=False,
):
    brain = policy(track, hidden)
    if (
        weights.ndim != 2
        or weights.shape[-1] != brain.dimensions
        or not len(weights)
        or weights.dtype != torch.float32
    ):
        raise ValueError("Use complete float32 steering networks")
    body = Organism(
        1,
        SurfaceArray(track, ground, contact=contact),
        brain,
        HeadingBody(track),
        CohortGenome(weights),
    )
    world = Abrasion(
        track, ground, cover, replicas=replicas, visible=visible, fixed=fixed
    )
    return Engine(world, {world.name: body}).to(weights.device)


@torch.inference_mode()
def harvest(sim, seed, worlds, steps):
    state = sim.start(worlds, seed=seed)
    income = []
    for _ in range(steps):
        step = sim(state)
        state = step.state
        income.append(step.records[sim.habitat.name].events["received"].squeeze(-1))
    return torch.stack(income).sum(0)


def settings(seed, key, search):
    return {
        "seed": seed,
        "training": key,
        "track": asdict(TRACKS[key]),
        "search": asdict(search),
        "cover": asdict(COVER),
        "cells": GROUND.cells,
        "span": GROUND.span,
    }


@torch.inference_mode()
def optimize(seed, key, device="cpu", *, search=SEARCH, every=8):
    weights = torch.zeros(
        search.candidates, policy(hidden=search.hidden).dimensions, device=device
    )
    worlds = search.candidates * search.replicates
    sim = build(
        weights, track=TRACKS[key], hidden=search.hidden, replicas=search.replicates
    )

    def evaluate(start, steps):
        return harvest(sim, start, worlds, steps)

    return {
        "settings": settings(seed, key, search),
        "columns": list(COLUMNS),
        **select_weights(weights, evaluate, search, seed, key, every=every),
        "device": str(device),
        "torch": str(torch.__version__),
    }


def validate(record, seed, key, search=SEARCH):
    w, scale, trace = (torch.tensor(record[k]) for k in ("weights", "scale", "trace"))
    if (
        record["settings"] != settings(seed, key, search)
        or record["columns"] != list(COLUMNS)
        or w.shape != (policy(hidden=search.hidden).dimensions,)
        or w.shape != scale.shape
        or trace.shape != (search.generations, len(COLUMNS))
        or any(
            x.dtype != torch.float32 or not x.isfinite().all()
            for x in (w, scale, trace)
        )
        or scale.min() < search.floor - 1e-7
        or trace.min() < 0
        or trace[:, 1].max() > search.steps * COVER.rate + 1e-5
        or (trace[:, 0] > trace[:, 1] + 1e-5).any()
        or not torch.isclose(scale.mean(), trace[-1, -1])
    ):
        raise ValueError("Changed physics, steering network or search history")
    return w


def study(
    out=FITS,
    device="cpu",
    *,
    seeds=SEEDS,
    search=SEARCH,
    resume=False,
    audit=False,
    reproduce=False,
):
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or set(seeds) - set(SEEDS)
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Choose distinct registered searches and one mode")
    for seed in seeds:
        for key in TRACKS:
            path = out / f"{key}-{seed}.json"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                data = load(path)
                validate(data, seed, key, search)
            if not reuse or reproduce:
                current = optimize(seed, key, device, search=search)
                validate(current, seed, key, search)
                if reproduce and any(
                    current[k] != data[k] for k in ("trace", "weights", "scale")
                ):
                    raise ValueError("Search trajectory differs from the archive")
                if not reuse:
                    save(path, current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FITS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    mode = parser.add_mutually_exclusive_group()
    for option in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
