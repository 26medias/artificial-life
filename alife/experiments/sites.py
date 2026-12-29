"""Compare return to two former intake locations after a change in current need."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import sites as a
from alife.analysis.estimates import paired_blocks
from alife.experiments import evaluate_homing as h
from alife.experiments.archive import load, save
from alife.experiments.route_trials import ROOT

SEEDS = h.e.SEEDS
COUNT = 512
BOOT = 867201
OUT = Path("runs/sites")
SHAPES = tuple(a.p.SHAPES)
SPACES = {"plane": 2, "volume": 3}
MAIN = "plane.opposite.fixed-repeated.intact.score"


def settings(seed, root, policies, baseline, count):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return {
        "version": 1,
        "seed": seed,
        "count": count,
        "encoder": digest(root / f"{seed - h.e.prior.OFFSET}.json.gz"),
        "policies": {
            k: digest(d / f"{seed}.json.gz")
            for k, d in (("fixed", policies), ("repeated", baseline))
        },
        "bodies": {
            f"{key}.{shape}": {
                "dimension": d,
                "shape": shape,
                "seed": seed + 700000 + 10000 * (d - 2) + 1000 * i,
            }
            for key, d in SPACES.items()
            for i, shape in enumerate(SHAPES)
        },
        "arms": list(a.ARMS),
        "copies": [list(pair) for pair in a.COPIES],
        "references": list(a.p.MODES),
        "moves": a.p.MOVES,
        "radius": a.p.RADIUS,
        "step": a.p.STEP,
    }


def trial(
    seed,
    *,
    out=OUT,
    root=ROOT,
    policies=h.e.POLICIES,
    baseline=h.e.prior.POLICIES,
    count=COUNT,
    device="cpu",
    audit=False,
    resume=False,
    reproduce=False,
):
    if sum((audit, resume, reproduce)) > 1 or seed not in SEEDS:
        raise ValueError("Choose one operation on a paired fit")
    begin = monotonic()
    cfg = settings(seed, root, policies, baseline, count)
    path = out / f"{seed}.json.gz"
    reading = audit or reproduce or (resume and path.exists())
    if reading:
        old = load(path)
        if old["settings"] != cfg or set(old["tests"]) != set(cfg["bodies"]):
            raise ValueError("World, policy or assay settings changed")
    if not reading or reproduce:
        _, (eye, nets) = h.experiment(policies, baseline).read(root, seed)
    tests = {}
    values = {}
    for name, info in cfg["bodies"].items():
        trials = a.cases(count=count, **info)
        # Bind all host draws to this record, including the forced histories.
        stamp = hashlib.sha256(repr(trials).encode()).hexdigest()
        if reading:
            record = old["tests"][name]
            if record["host"] != stamp:
                raise ValueError("A guided path or another input changed")
            data = record["commands"]
        if not reading or reproduce:
            commands = a.Batch(trials, device).measure(eye, nets)
            for mode in a.p.MODES:
                commands[mode] = a.reference(trials, mode)
            if reproduce and data != commands:
                raise ValueError("A command changed in the replay")
            data = commands
        row = a.inspect(trials, data, independent=audit)
        values.update({f"{name}.{k}": v for k, v in row.items()})
        tests[name] = {"host": stamp, "commands": data}
    if not reading:
        save(
            path,
            {
                "settings": cfg,
                "tests": tests,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    print(
        seed,
        *(
            f"{key}={values[key][0]:.6f}"
            for key in (
                MAIN,
                "plane.opposite.fixed.intact.score",
                "plane.opposite.repeated.intact.score",
                "plane.opposite.scarce.score",
                "volume.diagonal.fixed.intact.score",
            )
        ),
        "seconds",
        round(monotonic() - begin, 2),
        flush=True,
    )
    return values


def study(*, seeds=SEEDS, out=OUT, **options):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(SEEDS):
        raise ValueError("Use each trained pair at most once")
    fits = {seed: trial(seed, out=out, **options) for seed in seeds}
    if set(seeds) != set(SEEDS):
        return fits
    summary = paired_blocks(fits, SEEDS, development=1, seed=BOOT)
    file = out / "summary.json"
    if options.get("audit") or options.get("reproduce"):
        if load(file) != summary:
            raise ValueError("Unexpected site estimates")
    else:
        save(file, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--policies", type=Path, default=h.e.POLICIES)
    parser.add_argument("--baseline", type=Path, default=h.e.prior.POLICIES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    op = parser.add_mutually_exclusive_group()
    for key in ("resume", "audit", "reproduce"):
        op.add_argument("--" + key, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
