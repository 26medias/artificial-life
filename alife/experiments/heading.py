"""New sensory encoders and single-source policies for a prospective return test."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.experiments import homing as h
from alife.experiments import routes
from alife.experiments.archive import load, save

OUT = Path("runs/heading")
DATA = Path("results/heading")
ROOT = DATA / "encoders"
POLICIES = DATA / "policies"
SEEDS = tuple(range(317101, 317125))
SENSORS = tuple(s - h.prior.OFFSET for s in SEEDS)


def encoder_settings(seed):
    if seed not in SENSORS:
        raise ValueError("Use a new encoder seed")
    return {"seed": seed, "fit": asdict(routes.l.FIT)}


def restore_sensor(root, seed):
    archive = load(root / f"{seed}.json.gz")
    if archive["settings"] != encoder_settings(seed):
        raise ValueError("Different sensory fit")
    return routes.restore(archive["encoder"])


def encoders(
    *, out=OUT / "encoders", seeds=SEEDS, resume=False, audit=False, reproduce=False
):
    if (
        not seeds
        or set(seeds) - set(SEEDS)
        or len(seeds) != len(set(seeds))
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Use distinct starts and a single archive operation")
    for policy in seeds:
        seed = policy - h.prior.OFFSET
        record = out / f"{seed}.json.gz"
        seen = audit or reproduce or (resume and record.exists())
        if not seen or reproduce:
            fresh = {
                "settings": encoder_settings(seed),
                "encoder": routes.fit_encoder(seed, routes.l.FIT),
            }
            if reproduce and load(record) != fresh:
                raise ValueError("Encoder did not reproduce")
            if not seen:
                save(record, fresh)
        restore_sensor(out, seed)
        print("sensor", seed, flush=True)


def settings(seed, root, fit):
    if seed not in SEEDS:
        raise ValueError("Use a fresh starting point")
    source = root / f"{seed - h.prior.OFFSET}.json.gz"
    space = h.prior.SPACES["plane"]
    return {
        "seed": seed,
        "encoder": hashlib.sha256(source.read_bytes()).hexdigest(),
        "fit": asdict(fit),
        "architecture": h.prior.ARCH,
        "training_body": {**asdict(space), "shape": list(space.shape)},
        "motion_error": h.prior.learn.NOISE,
        "supply": "nearest_at_birth",
    }


FITS = replace(
    h.FITS,
    out=OUT / "policies",
    policies=POLICIES,
    seeds=SEEDS,
    read_sensor=restore_sensor,
    settings=settings,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("encoders", "policies"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true")
    ops = parser.add_mutually_exclusive_group()
    for k in ("audit", "reproduce", "resume"):
        ops.add_argument("--" + k, action="store_true")
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    op = args.pop("operation")
    if args["out"] is None:
        args["out"] = OUT / op
    if op == "encoders":
        if args.pop("graph") or args.pop("device") != "cpu":
            parser.error("Encoders use one CPU thread")
        args.pop("root")
        encoders(**args)
    else:
        FITS.study(**args)
