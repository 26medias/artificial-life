"""Matched testing of anticipation based on appearance, motion, or recent evidence."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments.approach import Probe, Return, summarize
from alife.experiments.conflict import (
    READOUTS,
    SPEEDS,
    Conflict,
    diagnostic,
    factorial,
)
from alife.experiments.conflict import SEED as CONFLICT_SEED
from alife.experiments.evaluate_navigation import free, save
from alife.experiments.motion import DESIGNS, SEEDS
from alife.experiments.navigation import read
from alife.habitats.encounters import FieldOfView, Passage
from alife.learning.encounters import Course, batch
from alife.spatial import normalize

TEST_SEED = 829313
FREE_SEED = 853751
KEY_SEED = 862317
GRID = (
    -0.125,
    -0.085,
    0.0,
    0.055,
    0.075,
    0.085,
    0.095,
    0.1,
    0.1025,
    0.105,
    0.1075,
    0.11,
    0.115,
    0.125,
    0.135,
    0.155,
)
STATES = (
    "intact",
    "reset",
    "no_recall",
    "no_plasticity",
    "no_regulation",
    "no_working",
    "no_motion",
    "no_feedback",
)
CHANGES = ("reverse_impact", "reverse_visual")
SAME = "familiar"
NEW = "novel"


class ReversedReading(FieldOfView):
    """Reflect one continuous receptor channel about 0.105 for a diagnostic test.

    Actual geometry, optical velocity and the sensor's other measurements stay
    intact. Use the normal contact law throughout.
    """

    def __init__(self, cfg, which):
        super().__init__(cfg)
        if not cfg.measure_speed or which not in CHANGES:
            raise ValueError("This intervention needs a measured speed")
        self.which = which

    def observe(self, fields, body):
        obs = super().observe(fields, body)
        key = "last_touch" if self.which == "reverse_impact" else "spectrum"
        reading = obs[key]
        origin = (0.105 - self.cfg.speed_zero) / self.cfg.speed_scale
        modified = 2 * origin * reading[..., -1:] - reading[..., -2:-1]
        obs[key] = torch.cat([reading[..., :-2], modified, reading[..., -1:]], -1)
        return obs


def configurations(cfg):
    base = replace(cfg, motion_probability=1.0)
    return {
        "speed": base,
        "material": replace(cfg, motion_probability=0.0),
        "variable": replace(cfg, motion_probability=0.5),
        "reversal": replace(base, reverse=True),
        "scrambled": replace(base, motion_probability=0.0, unpredictable=True),
        "drift": replace(base, aim=False),
        "weaker": replace(base, thrust=0.04),
    }


def test_probes(cfg, worlds, device):
    return {
        k: Probe(worlds, device, seed=TEST_SEED, receptor=cfg, conditioning_speed=s)
        for k, s in SPEEDS.items()
    }


def intervention(probe, model, condition, arm):
    """Alter the contact reading during conditioning or the eye at return."""
    default = probe.course.eye
    test = arm if arm not in CHANGES else "intact"
    if arm in CHANGES:
        alternate = ReversedReading(probe.cfg, arm).to(probe.bearing.device)
    try:
        if arm == "reverse_impact":
            probe.course.eye = alternate
        history = probe.histories(model, delays=(8,), intervention=test)[8]
        probe.course.eye = alternate if arm == "reverse_visual" else default
        responses = {}
        for speed, value in SPEEDS.items():
            for identity in (SAME, NEW):
                stimulus = Return(speed=value, novel=identity == NEW)
                response = probe.run(model, history, stimulus, intervention=test)
                responses[(condition, speed, identity)] = {
                    k: response[k] for k in READOUTS
                }
        return responses, history
    finally:
        probe.course.eye = default


def axes(responses):
    """Orient the per-world contrast toward the predicted effect of each cue."""
    reference = next(iter(responses.values()))
    if set(responses) != {
        (a, b, c) for a in SPEEDS for b in SPEEDS for c in (SAME, NEW)
    }:
        raise ValueError("Expected a balanced comparison of speed and appearance")
    result = {}
    for name in reference:
        terms = {"speed": [], "appearance": [], "global": []}
        for (a, b, c), scores in responses.items():
            gain, harm = scores[name].unbind(0)
            diff = gain - harm
            terms["speed"].append(diff if a == b else -diff)
            terms["appearance"].append(diff if c == SAME else -diff)
            terms["global"].append(diff)
        result[name] = {k: torch.stack(v).mean(0) for k, v in terms.items()}
    return result


def describe(values):
    out = {}
    for metric, terms in values.items():
        x = torch.stack(list(terms.values())).cpu().double()
        if not x.isfinite().all() or x.shape[1] < 2:
            raise ValueError("Invalid estimate")
        means = x.mean(1)
        errors = x.std(1) / x.shape[1] ** 0.5
        out[metric] = {
            t: {"mean": means[i].item(), "se": errors[i].item()}
            for i, t in enumerate(terms)
        }
    return out


def pack(responses, *, detail):
    return {
        k: {
            name: row[name]
            .to(torch.uint8 if name == "contact" else torch.float)
            .tolist()
            for name in (("contact", "radial") if detail else ("contact",))
        }
        for k, row in responses.items()
    }


@torch.no_grad()
def one(probes, model, arm, *, sweep=False):
    cells = {}
    curves = {}
    for k, p in probes.items():
        test, history = intervention(p, model, k, arm)
        cells.update(test)
        if sweep and arm == "intact":
            curves[k] = {}
            for speed in GRID:
                result = p.run(model, history, Return(speed=speed, novel=True))
                curves[k][str(speed)] = summarize({m: result[m] for m in READOUTS})
    labels = {".".join(k): v for k, v in cells.items()}
    record = {
        "scores": describe(axes(cells)),
        "cells": {k: summarize(v) for k, v in labels.items()},
    }
    if curves:
        record["sweep"] = curves
    return record, pack(labels, detail=arm == "intact")


@torch.no_grad()
def two(probe, model, arm):
    data = factorial(probe, model, intervention=arm)
    labels = {
        ".".join([polarity, cue.material, cue.speed]): v
        for (polarity, cue), v in data.items()
    }

    def compare(values):
        stats = summarize(values)
        for item in stats.values():
            item["material_history"] = item.pop("after_gain")
            item["motion_history"] = item.pop("after_harm")
        return stats

    record = {
        "scores": describe(diagnostic(data)),
        "cells": {k: compare(v) for k, v in labels.items()},
    }
    return record, pack(labels, detail=arm == "intact")


@torch.no_grad()
def key_report(model, cfg, n=4096):
    device = next(model.parameters()).device
    rng = RandomStream(KEY_SEED, "cpu", "kinematics")
    first = normalize(rng.normal(n, cfg.channels)).to(device)
    other = normalize(rng.normal(n, cfg.channels)).to(device)

    def key(material, speed):
        if cfg.measure_speed:
            one = material.new_ones(len(material), 1)
            signal = (speed - cfg.speed_zero) / cfg.speed_scale
            material = torch.cat([material, one * signal, one], -1)
        return model.key(material)

    a = key(first, SPEEDS["slow"])
    result = {}
    for case, x, speed in [
        ("speed", first, SPEEDS["fast"]),
        ("appearance", other, SPEEDS["slow"]),
        ("both", other, SPEEDS["fast"]),
    ]:
        sim = (a * key(x, speed)).sum(-1)
        result[case] = {
            "mean_cosine": sim.mean().item(),
            "merge_fraction": (sim >= model.memory.match).float().mean().item(),
        }
    return result


def study(
    root,
    out,
    device,
    *,
    seeds=SEEDS,
    designs=tuple(DESIGNS),
    worlds=2048,
    controls=True,
):
    if worlds < 2:
        raise ValueError("Use at least two paired worlds")
    results = []
    for design in designs:
        cfg = DESIGNS[design]
        probes = test_probes(cfg, worlds, device)
        six = Conflict(worlds, device, receptor=cfg)
        layouts = Layout(worlds, 1, torch.device("cpu"))
        tests = {}
        for name, target in configurations(cfg).items():
            examples, draws = batch(target, layouts, FREE_SEED, 0)
            tests[name] = Course(target, device), examples.to(device), draws.to(device)
        for seed in seeds:
            code = f"{design}-{seed}"
            model, meta = read(root / f"{code}.json.gz", device)
            if (
                meta["seed"] != seed
                or meta["condition"] != design
                or Passage(**meta["world"]) != cfg
                or model.spec.channels != cfg.feature_width
            ):
                raise ValueError("Unexpected fit")
            row = {
                "design": design,
                "seed": seed,
                "budget": meta["budget"],
                "fit": meta["fit"],
                "keys": key_report(model, cfg),
                "free": {},
                "single": {},
                "six": {},
            }
            raw = {"free": {}, "single": {}, "six": {}}
            for name, args in tests.items():
                row["free"][name], ledger = free(model, *args)
                raw["free"][name] = ledger.tolist()
            interventions = STATES + (CHANGES if cfg.measure_speed else ())
            for arm in interventions if controls else ("intact",):
                row["single"][arm], raw["single"][arm] = one(
                    probes, model, arm, sweep=True
                )
                if arm in (
                    "intact",
                    "no_recall",
                    "no_working",
                    "no_regulation",
                    "no_plasticity",
                ):
                    row["six"][arm], raw["six"][arm] = two(six, model, arm)
            save(out / f"{code}.json.gz", raw)
            results.append(row)
            print(
                code,
                "speed / appearance",
                *[
                    round(row["single"]["intact"]["scores"]["contact"][k]["mean"], 4)
                    for k in ("speed", "appearance")
                ],
                "conflict",
                round(row["six"]["intact"]["scores"]["contact"]["conflict"]["mean"], 4),
                "net",
                *[
                    round(row["free"][k]["net"], 3)
                    for k in ("speed", "material", "variable")
                ],
                flush=True,
            )
    summary = {
        "worlds": worlds,
        "free_seed": FREE_SEED,
        "probe_seed": TEST_SEED,
        "conflict_seed": CONFLICT_SEED,
        "key_seed": KEY_SEED,
        "device": str(device),
        "torch": str(torch.__version__),
        "grid": GRID,
        "conditions": {name: asdict(DESIGNS[name]) for name in designs},
        "records": results,
    }
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/motion"))
    p.add_argument("--out", type=Path, default=Path("runs/motion-eval"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--designs", choices=DESIGNS, nargs="+", default=tuple(DESIGNS))
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--device", default="cpu")
    p.add_argument("--controls", action=argparse.BooleanOptionalAction, default=True)
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
