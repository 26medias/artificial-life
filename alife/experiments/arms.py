"""Separate a larger body from a higher weight on the same physical actions."""

from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import asdict
from pathlib import Path

import torch

from alife.core import Controller
from alife.experiments import roaming as r
from alife.experiments.archive import load, save
from alife.habitats.roaming import mounted

DESIGN = r.Design(worlds=512, batches=8, steps=48, first=336101)
CONDITIONS = {
    "four": (4, 1.0),
    "double": (4, 2.0),
    "eight": (8, 1.0),
    "half": (8, 0.5),
}
SETTINGS = ("limited_anchor", "limited_stride", "anchor", "stride")
OUT = Path("runs/arms")
SOURCE = r.ROOT
FIT = "immediate"
DEVELOPMENT = r.SEEDS[:2]
FOLLOW = r.SEEDS[2:]


def explicit(probabilities, multiplier):
    """Duplicate eat or wait, renormalize, and collapse identical outcomes."""
    if multiplier == 1:
        return probabilities
    if multiplier not in (0.5, 2):
        raise ValueError("Only duplicating one side is supported")
    n = probabilities.shape[-1] - 1
    m = 2 if multiplier == 2 else 1
    wait = 3 - m
    waiters = probabilities[..., :1].repeat_interleave(wait, -1)
    actions = probabilities[..., 1:].repeat_interleave(m, -1)
    p = torch.cat((waiters, actions), -1)
    p = p / p.sum(-1, keepdim=True)
    a = p[..., :wait].sum(-1, keepdim=True)
    b = p[..., wait:].unflatten(-1, (n, m)).sum(-1)
    return torch.cat((a, b), -1)


class Choice(Controller):
    """Modify action sampling without changing the animal's receptors or motor."""

    def __init__(self, brain, scale):
        super().__init__()
        if scale not in (0.5, 1, 2):
            raise ValueError("Use the planned controls")
        self.brain = brain
        self.scale = scale
        self.worst = 0.0

    def initial(self, layout, genes):
        return self.brain.initial(layout, genes)

    def forward(self, obs, memory, genes, rng):
        x = obs["sites"]
        draw = rng.uniform(*x.shape[:2], dtype=x.dtype)
        ordinary = self.brain.step(obs, memory, draw=draw)
        if self.scale == 1:
            return ordinary
        bias = x.new_full(x.shape[:-1], math.log(self.scale))
        bias = torch.cat((torch.zeros_like(bias[..., :1]), bias), -1)
        decision = self.brain.step(obs, memory, draw=draw, motor_bias=bias)
        # Verification uses an independent construction at the same history.
        # The second evaluation has no access to the first one's action.
        expected = explicit(ordinary.signals["probability"].double(), self.scale)
        for key in ("recall", "levels"):
            if not torch.equal(ordinary.signals[key], decision.signals[key]):
                raise ValueError("Command weights changed a pre-action signal")
        error = (expected - decision.signals["probability"]).abs().max().item()
        if not error < 1e-5:
            raise ValueError("Collapsed copies disagree with the weights")
        self.worst = max(self.worst, error)
        return decision


class Check(r.Observer):
    def errors(self, sensor, values):
        noise = sensor.fork("measurement").normal(*values.shape[:2], 4, 6)
        if values.shape[-2] == 4:
            return noise
        # Independently place the measured channels in the archived body order.
        out = torch.empty_like(values)
        out[..., ::2, :] = noise
        out[..., 1::2, :] = sensor.fork("between").normal(*noise.shape)
        return out


def engine(model, setting, variant):
    if setting not in SETTINGS or variant not in CONDITIONS:
        raise ValueError("Unknown arm comparison")
    anchor, growth, _ = r.SETTINGS[setting]
    n, scale = CONDITIONS[variant]
    return mounted(
        Choice(model, scale),
        tuple(range(0, 8, 8 // n)),
        walk=not anchor,
        regrowth=growth,
    )


def metadata(seed, design, root=SOURCE):
    source = root / f"{FIT}-{seed}.json.gz"
    return {
        "seed": seed,
        "design": asdict(design),
        "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        "variants": {k: list(v) for k, v in CONDITIONS.items()},
        "settings": list(SETTINGS),
    }


def readout(sim, setting, design, first, *, saved=None):
    def opening(state, step):
        if state.tick == 0:
            p = step.records["bodies"].signals["probability"]
            first.append(float((1 - p[..., 0].double()).mean()))

    return [
        r.sample(
            sim,
            setting,
            FIT,
            design.first + i,
            design,
            saved=saved[i] if saved is not None else None,
            monitor=opening,
            observer_type=Check,
        )
        for i in range(design.batches)
    ]


def subject(seed, out=OUT, design=DESIGN, *, mode="run", root=SOURCE):
    if mode not in ("run", "replay", "repeat") or seed not in r.SEEDS:
        raise ValueError("Unknown mode or network")
    file = out / "traces" / f"{seed}.json.gz"
    record = metadata(seed, design, root)
    saved = load(file) if mode != "run" else None
    if saved is not None and any(saved[k] != record[k] for k in record):
        raise ValueError("Mismatched settings or network")
    model = r.h.read(root, FIT, seed)
    record["cases"] = {}
    for setting in SETTINGS:
        for variant in CONDITIONS:
            sim = engine(model, setting, variant)
            key = setting + "." + variant
            a = []
            prior = saved["cases"][key] if mode == "replay" else None
            batches = readout(
                sim, setting, design, a, saved=prior["batches"] if prior else None
            )
            record["cases"][key] = {
                "batches": batches,
                "first": prior["first"] if prior else a,
                "largestError": prior["largestError"]
                if prior
                else sim.groups["bodies"].controller.worst,
            }
            stats = r.inspect(batches, setting, design)
            print(
                seed,
                key,
                round(stats["active"].item(), 4),
                round(stats["survivors"].item(), 4),
                flush=True,
            )
    if mode == "run":
        save(file, record)
    elif record != saved:
        raise ValueError(f"Could not reproduce {seed} in {mode} mode")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", nargs="+", type=int, choices=r.SEEDS, default=r.SEEDS)
    p.add_argument("--mode", choices=("run", "repeat", "replay"), default="run")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(1)
    for s in args.seed:
        subject(s, args.out, mode=args.mode)
