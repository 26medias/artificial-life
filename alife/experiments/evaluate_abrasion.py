"""Measure food made available by an object on identical realized paths."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from alife.analysis.abrasion import replay
from alife.analysis.estimates import paired_curves
from alife.experiments import abrasion as a
from alife.experiments.archive import load, save
from alife.experiments.group_tests import controls

OUT = Path("runs/evaluation-abrasion")
BOOT = 176301


@dataclass(frozen=True)
class Condition:
    network: str
    track: a.Track = a.TRACK
    visible: bool = True
    contact: bool = True
    fixed: bool = False


TRANSFERS = {
    "large": replace(a.TRACK, disk=0.18, mass=4.0),
    "small": replace(a.TRACK, radius=0.065, speed=0.072, turn=0.31),
}
CASES = {
    **{
        k: Condition(k)
        for k in ("rough", "smooth", "straight", "neutral", "unselected")
    },
    **{f"{k}_polished": Condition(k, a.TRACKS["smooth"]) for k in a.TRACKS},
    "invisible": Condition("rough", visible=False),
    "blank": Condition("rough", contact=False),
    "fixed": Condition("rough", fixed=True),
    **{
        f"{k}_{t}": Condition(k, track)
        for k in a.TRACKS
        for t, track in TRANSFERS.items()
    },
}


def controllers(seed, root, search=a.SEARCH):
    weights, hashes = {}, {}
    for k in a.TRACKS:
        path = root / f"{k}-{seed}.json"
        weights[k] = a.validate(load(path), seed, k, search)
        hashes[k] = hashlib.sha256(path.read_bytes()).hexdigest()
    refs = controls(search, len(weights["rough"]), seed, "cpu")
    return {**weights, **refs}, hashes


def observe(condition, weights, device, seed, worlds, search):
    sim = a.build(
        weights[None].to(device),
        track=condition.track,
        visible=condition.visible,
        fixed=condition.fixed,
        contact=condition.contact,
        hidden=search.hidden,
    )
    return {k: v.tolist() for k, v in replay(sim, seed, worlds, search.steps).items()}


def inspect(raw, condition, worlds, steps):
    counts = ("impulses", "visits", "longest")
    metrics = (
        "intake",
        "alone",
        "stock",
        "alone_stock",
        "refill",
        "alone_refill",
        "distance",
        "displaced",
        "separation",
        *counts,
    )
    if set(raw) != set(metrics):
        raise ValueError("Missing physical measurements")
    v = {k: torch.tensor(raw[k], dtype=torch.float64) for k in metrics}
    if any(
        x.shape != (worlds,) or not x.isfinite().all() or x.min() < 0
        for x in v.values()
    ):
        raise ValueError("Invalid per-world measurements")
    if any((v[k] != v[k].round()).any() or v[k].max() > steps for k in counts):
        raise ValueError("Invalid tick counts")
    cfg = condition.track
    stock = a.GROUND.cells**2
    error = (
        torch.stack(
            (
                stock + v["refill"] - v["stock"] - v["intake"],
                stock + v["alone_refill"] - v["alone_stock"] - v["alone"],
            )
        )
        .abs()
        .amax()
    )
    benefit = v["intake"] - v["alone"]
    if (
        error > 5e-4
        or v["stock"].max() > stock + 1e-6
        or v["alone_stock"].max() > stock + 1e-6
        or max(v["intake"].max(), v["alone"].max()) > steps * a.COVER.rate + 1e-5
        or v["separation"].min() < cfg.radius + cfg.disk - 2e-6
        or v["separation"].max() > cfg.side / (2**0.5) + 1e-6
        or (v["longest"] > v["impulses"]).any()
        or ((v["longest"] == 0) != (v["impulses"] == 0)).any()
        or ((v["impulses"] == 0) & (v["displaced"] > 0)).any()
        or ((v["visits"] > 0) & (v["displaced"] == 0)).any()
        or ((v["visits"] == 0) & (benefit != 0)).any()
        or (v["visits"] >= steps).any()
        or (condition.fixed and v["displaced"].any())
        or (cfg.roughness == 0 and v["visits"].any())
        or (benefit < -1e-5).any()
    ):
        raise ValueError("Contact, path or surface accounting failed")
    values = {
        **v,
        "benefit": benefit,
        "any_impulse": (v["impulses"] > 0).double(),
        "any_visit": (v["visits"] > 0).double(),
    }
    return {
        "means": {k: float(t.mean()) for k, t in values.items()},
        "error": float(error),
    }


def summarize(records, *, repeats=32768):
    if set(records) != set(a.SEEDS) or any(
        set(x) != set(CASES) for x in records.values()
    ):
        raise ValueError("One observation per seed and intervention required")
    keys = records[a.SEEDS[0]]["rough"]["means"]
    values = {
        f"{case}.{k}": torch.tensor(
            [[records[s][case]["means"][k]] for s in a.SEEDS], dtype=torch.float64
        )
        for case in CASES
        for k in keys
    }
    contrasts = {}
    for k in keys:
        base = values["rough." + k]
        contrasts["rough." + k] = base
        for case in CASES:
            if case != "rough":
                contrasts[f"rough-{case}.{k}"] = base - values[f"{case}.{k}"]
        for t in (*TRANSFERS, "polished"):
            contrasts[f"rough_{t}-smooth_{t}.{k}"] = (
                values[f"rough_{t}.{k}"] - values[f"smooth_{t}.{k}"]
            )
        contrasts[f"smooth-smooth_polished.{k}"] = (
            values[f"smooth.{k}"] - values[f"smooth_polished.{k}"]
        )
    return {
        "seeds": list(a.SEEDS),
        "cases": list(CASES),
        "fits": {str(k): v for k, v in records.items()},
        "means": {k: float(x.mean()) for k, x in values.items()},
        "intervals": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def study(
    root=a.FITS,
    out=OUT,
    device="cpu",
    *,
    seeds=a.SEEDS,
    worlds=256,
    search=a.SEARCH,
    repeats=32768,
    resume=False,
    audit=False,
    reproduce=False,
):
    if (
        not seeds
        or set(seeds) - set(a.SEEDS)
        or len(set(seeds)) != len(seeds)
        or worlds < 1
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError(
            "Select distinct registered pairs, positive world count and one mode"
        )
    records = {}
    for seed in seeds:
        networks, hashes = controllers(seed, root, search)
        world_seed = 176201 + a.SEEDS.index(seed)
        records[seed] = {}
        for case, spec in CASES.items():
            weights = networks[spec.network]
            path = out / f"{case}-{seed}.json.gz"
            settings = {
                "seed": seed,
                "world_seed": world_seed,
                "worlds": worlds,
                "search": asdict(search),
                "case": case,
                "condition": asdict(spec),
                "hashes": hashes,
                "controller": weights.tolist(),
                "cover": asdict(a.COVER),
                "cells": a.GROUND.cells,
                "span": a.GROUND.span,
            }
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                data = load(path)
                if data["settings"] != settings:
                    raise ValueError("Changed controller or evaluation protocol")
            if not reuse or reproduce:
                raw = observe(spec, weights, device, world_seed, worlds, search)
                if reproduce and data["results"] != raw:
                    raise ValueError("Different path or settlement")
                data = {
                    "settings": settings,
                    "results": raw,
                    "torch": str(torch.__version__),
                    "device": str(device),
                }
            result = inspect(data["results"], spec, worlds, search.steps)
            records[seed][case] = result
            if not reuse:
                save(path, data)
            print(
                seed,
                case,
                *(
                    round(result["means"][k], 5)
                    for k in (
                        "intake",
                        "alone",
                        "benefit",
                        "impulses",
                        "visits",
                        "displaced",
                    )
                ),
                flush=True,
            )
    if set(seeds) == set(a.SEEDS):
        summary = summarize(records, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != summary:
                raise ValueError("Summary differs from paired measurements")
        else:
            save(path, summary)
        return summary
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=a.FITS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=a.SEEDS)
    mode = parser.add_mutually_exclusive_group()
    for option in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
