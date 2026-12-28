"""Evolve which bodily changes reinforce an individual's motor commands."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_blocks
from alife.core import Genome, Trait
from alife.experiments import brood as b
from alife.experiments import plasticity as p
from alife.experiments.archive import load, save
from alife.habitats.brood import build
from alife.neural.motor_history import InheritedMeasure, Practice

ROOT = Path("results/valuation/policies")
OUT = Path("runs/valuation/populations")
SEEDS = b.h.VALUATION
DESIGN = replace(p.DESIGN, first=196101)
BOOT = 196201
TRAITS = ("fuel", "integrity", "export", "marker")
SURVEY = p.Survey(TRAITS)
MUTATION = 0.15
EXPRESSION = ("full", "reserves", "silent")
SUPPLY = {"anchor": 0.30, "stride": 0.30, "enough": 0.50}
ARMS = tuple(
    f"{mode}.{body}.{w}" for mode in b.MODES for body in SUPPLY for w in EXPRESSION
)
PRIMARY = "immediate.anchor.full-reserves.last_export"


def engine(model, body, expression, *, life=b.LIFE, genome=None, debug=False):
    if body not in SUPPLY or expression not in EXPRESSION:
        raise ValueError("Unknown setting or gene expression")
    if genome is None:
        locus = Trait(0.0, mutation=MUTATION, low=-1.5, high=1.5)
        genome = Genome(**dict.fromkeys(TRAITS, locus))
    readout = InheritedMeasure(TRAITS[:2], "export" if expression == "full" else None)
    policy = Practice(
        model,
        (12.0, 12.0),
        b.RULE,
        learn=expression != "silent",
        outflow_key="outflow",
        measure=readout,
    )
    return build(
        policy,
        genome,
        life,
        anchored=body != "stride",
        regrowth=SUPPLY[body],
        sense_outflow=True,
        debug=debug,
    )


def inspect(row, expression, design=DESIGN, life=b.LIFE):
    if expression not in EXPRESSION:
        raise ValueError("Unknown intervention")
    h = p.validate_history(row, expression != "silent", design, life, SURVEY)
    # For an equal debit from two stores, this coefficient multiplies
    # the sum paid above or below what would exactly cancel the loss.
    if expression == "full":
        h["net_export"] = (
            h["last_export"] - (h["last_fuel"] + h["last_integrity"]) * 0.5
        )
    elif expression == "reserves":
        h["net_export"] = -(h["last_fuel"] + h["last_integrity"]) * 0.5
    else:
        h["net_export"] = torch.zeros_like(h["last_export"])
    fields = (
        "occupied",
        "duration",
        "births",
        "size",
        "decisions",
        "max_gen",
        "starved",
        "injured",
        "both",
        "expired",
        "fraction_adapted",
        "net_export",
        *TRAITS,
        *("last_" + k for k in TRAITS),
        *("selection_" + k for k in TRAITS),
        *(
            k + "_" + term
            for k in TRAITS
            for term in ("birth", "death", "transmission")
        ),
    )
    return {k: h[k].mean(1) for k in fields}


def contrasts(rows):
    if set(rows) != set(ARMS):
        raise ValueError("Need all comparisons for one fitted pair")
    out = {arm + "." + k: x for arm, entry in rows.items() for k, x in entry.items()}
    for mode in b.MODES:
        for body in SUPPLY:
            base = f"{mode}.{body}."
            for a, z in (
                ("full", "reserves"),
                ("full", "silent"),
                ("reserves", "silent"),
            ):
                for k, v in rows[base + a].items():
                    out[f"{base}{a}-{z}.{k}"] = v - rows[base + z][k]
    return out


def trial(
    seed,
    arm,
    out,
    *,
    root=ROOT,
    design=DESIGN,
    life=b.LIFE,
    block=b.BLOCK,
    capture=0,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
):
    if seed not in SEEDS or arm not in ARMS or sum((resume, audit, reproduce)) > 1:
        raise ValueError("Invalid population trial")
    mode, body, expression = arm.split(".")
    path = out / f"{arm}-{seed}.json.gz"
    cfg = {
        "fit": seed,
        "arm": arm,
        "life": asdict(life),
        "rule": asdict(b.RULE),
        "seed": design.first + SEEDS.index(seed),
        "ticks": list(design.ticks),
        "worlds": design.worlds,
        "block": block,
        "rate": SUPPLY[body],
        "mutation": MUTATION,
        "traits": list(TRAITS),
        "source": hashlib.sha256(
            (root / f"{mode}-{seed}.json.gz").read_bytes()
        ).hexdigest(),
    }
    model = b.h.read(root, mode, seed)
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != cfg:
            raise ValueError("Changed policy or valuation conditions")
        row = saved["results"]
    if not reuse or reproduce:
        sim = engine(model, body, expression, life=life).to(device)
        new = p.run(
            sim, cfg["seed"], design, block=block, capture=capture, survey=SURVEY
        )
        if reproduce and new != row:
            raise ValueError("Population trajectory or inherited coefficients changed")
        row = new
    report = inspect(row, expression, design, life)
    if not reuse:
        save(
            path,
            {
                "settings": cfg,
                "results": row,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return report


def study(out=OUT, *, arms=ARMS, seeds=SEEDS, design=DESIGN, repeats=32768, **kwargs):
    if any(
        not a or len(a) != len(set(a)) or set(a) - set(valid)
        for a, valid in ((arms, ARMS), (seeds, SEEDS))
    ):
        raise ValueError("Use distinct fits and conditions")
    fits = {}
    for seed in seeds:
        rows = {}
        for arm in arms:
            start = monotonic()
            row = trial(seed, arm, out, design=design, **kwargs)
            rows[arm] = row
            names = (
                "last_fuel",
                "last_integrity",
                "last_export",
                "net_export",
                "occupied",
                "births",
            )
            print(
                seed,
                arm,
                *(f"{k}={row[k][-1]:.4f}" for k in names),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
        if set(arms) == set(ARMS):
            fits[seed] = contrasts(rows)
            print(seed, PRIMARY, round(float(fits[seed][PRIMARY][-1]), 5), flush=True)
    if set(fits) == set(SEEDS):
        path = out / "summary.json"
        summary = paired_blocks(fits, SEEDS, development=0, seed=BOOT, repeats=repeats)
        summary["ticks"] = list(design.ticks)
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Changed aggregation of inherited measures")
        else:
            save(path, summary)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    group = parser.add_mutually_exclusive_group()
    for operation in ("resume", "reproduce", "audit"):
        group.add_argument("--" + operation, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
