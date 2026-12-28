"""Reconstruct the starting population and separate selection from sampling."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from alife.analysis.abrasion import replay
from alife.analysis.estimates import paired_curves
from alife.core import RandomStream
from alife.experiments import abrasion as a
from alife.experiments import evaluate_abrasion as e
from alife.experiments.archive import load, save
from alife.learning.evolution import Distribution

BOOT = 176551
GROUPS = ("first", "initial", "rough", "smooth", "center")
ROOT = Path("results/abrasion/policies")
OUT = Path("runs/first-draw")


def networks(seed, root=ROOT, search=a.SEARCH):
    hashes, populations = {}, {}
    for k in a.TRACKS:
        path = root / f"{k}-{seed}.json"
        data = load(path)
        w = a.validate(data, seed, k, search)
        hashes[k] = hashlib.sha256(path.read_bytes()).hexdigest()
        populations[k] = Distribution(w, torch.tensor(data["scale"]))
        if k == "rough":
            expected = data["trace"][0]

    dist = Distribution.start(len(w), search.spread, "cpu")
    mutation = RandomStream(seed, "cpu", "search", "0").fork("mutation")
    initial = dist.sample(search.candidates, mutation)

    def sample(population):
        # Pair the innovations, with a key unused by either search.
        return population.sample(
            search.candidates, RandomStream(seed, "cpu", "audit-draws")
        )

    rows = [
        initial,
        sample(dist),
        sample(populations["rough"]),
        sample(populations["smooth"]),
        populations["rough"].center[None],
    ]
    return torch.cat(rows), hashes, expected


def check_training(scores, candidates, expected, search):
    values = torch.tensor(scores)
    if (
        values.shape != (search.candidates,)
        or not values.isfinite().all()
        or values.min() < 0
        or values.max() > a.COVER.rate * search.steps + 1e-5
    ):
        raise ValueError("Invalid first generation scores")
    start = Distribution.start(candidates.shape[1], search.spread, "cpu")
    updated = start.select(
        candidates, values, search.elite, rate=search.rate, floor=search.floor
    )
    actual = torch.stack(
        [values.mean(), values.max(), values.std(), updated.scale.mean()]
    )
    if actual.tolist() != expected:
        raise ValueError("First generation disagrees with the original run")
    return int(values.argmax())


@torch.inference_mode()
def evaluate(weights, seed, expected, worlds, search, block):
    first = weights[: search.candidates]
    train = a.build(first, hidden=search.hidden, replicas=search.replicates)
    scores = a.harvest(
        train, 10000 * seed, len(first) * search.replicates, search.steps
    )
    values = scores.view(len(first), -1).mean(-1).tolist()
    nominated = check_training(values, first, expected, search)
    # The test worlds are never consulted to pick this index.
    records = []
    world_seed = 176501 + a.SEEDS.index(seed)
    for subset in weights.split(block):
        sim = a.build(subset, hidden=search.hidden, replicas=worlds)
        records.append(replay(sim, world_seed, len(subset) * worlds, search.steps))
    return {
        "training": values,
        "winner": nominated,
        "results": {k: torch.cat([r[k] for r in records]).tolist() for k in records[0]},
    }


def inspect(data, weights, expected, worlds, search):
    n = search.candidates
    i = check_training(data["training"], weights[:n], expected, search)
    if i != data["winner"] or len(weights) != 4 * n + 1:
        raise ValueError("Changed first-round choice or count")
    raw = data["results"]
    check = e.inspect(raw, e.CASES["rough"], len(weights) * worlds, search.steps)
    means = {}
    arrays = {}
    outcomes = {
        k: torch.tensor(raw[k], dtype=torch.float64).view(len(weights), worlds).mean(1)
        for k in ("intake", "alone", "displaced", "impulses", "visits")
    }
    outcomes["benefit"] = outcomes["intake"] - outcomes["alone"]
    for name, x in outcomes.items():
        for group, values in zip(GROUPS, x.split(n), strict=True):
            means[group + "." + name] = float(values.mean())
            arrays[group + "." + name] = values.tolist()
        means["winner." + name] = float(x[i])
    return {
        "winner": i,
        "means": means,
        "by_candidate": arrays,
        "error": check["error"],
    }


def summarize(records, repeats=32768):
    if set(records) != set(a.SEEDS):
        raise ValueError("Every search required")
    values = {
        k: torch.tensor(
            [[records[s]["means"][k]] for s in a.SEEDS], dtype=torch.float64
        )
        for k in records[a.SEEDS[0]]["means"]
    }
    differences = {}
    for left, right in (
        ("center", "winner"),
        ("winner", "first"),
        ("rough", "initial"),
        ("rough", "smooth"),
        ("center", "rough"),
    ):
        for name in ("intake", "benefit", "displaced", "visits", "impulses"):
            differences[f"{left}-{right}.{name}"] = (
                values[left + "." + name] - values[right + "." + name]
            )
    return {
        "seeds": list(a.SEEDS),
        "fits": {str(k): v for k, v in records.items()},
        "means": {k: float(v.mean()) for k, v in values.items()},
        "intervals": paired_curves(differences, seed=BOOT, repeats=repeats),
    }


def study(
    root=ROOT,
    out=OUT,
    *,
    search=a.SEARCH,
    worlds=32,
    block=16,
    seeds=a.SEEDS,
    resume=False,
    reproduce=False,
    audit=False,
    repeats=32768,
):
    if (
        min(worlds, block) < 1
        or not seeds
        or set(seeds) - set(a.SEEDS)
        or len(seeds) != len(set(seeds))
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Invalid search, world count or mode")
    records = {}
    for seed in seeds:
        weights, hashes, expected = networks(seed, root, search)
        settings = {
            "search": asdict(search),
            "seed": seed,
            "hashes": hashes,
            "groups": list(GROUPS),
            "worlds": worlds,
            "block": block,
            "test_seed": 176501 + a.SEEDS.index(seed),
            "track": asdict(a.TRACK),
            "cells": a.GROUND.cells,
            "span": a.GROUND.span,
            "cover": asdict(a.COVER),
        }
        path = out / f"draw-{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            saved = load(path)
            if saved["settings"] != settings:
                raise ValueError("Changed search, worlds or conditions")
        if not reuse or reproduce:
            trial = evaluate(weights, seed, expected, worlds, search, block)
            if reproduce and trial != saved["data"]:
                raise ValueError("Different samples or paths")
        else:
            trial = saved["data"]
        row = inspect(trial, weights, expected, worlds, search)
        records[seed] = row
        if not reuse:
            save(
                path,
                {"settings": settings, "data": trial, "torch": str(torch.__version__)},
            )
        print(
            seed,
            row["winner"],
            *(
                round(row["means"][k + ".intake"], 5)
                for k in ("first", "winner", "center", "initial", "rough", "smooth")
            ),
            flush=True,
        )
    if set(seeds) == set(a.SEEDS):
        result = summarize(records, repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if result != load(path):
                raise ValueError("Inconsistent first generation results")
        else:
            save(path, result)
        return result
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=a.SEEDS)
    mode = parser.add_mutually_exclusive_group()
    for option in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
