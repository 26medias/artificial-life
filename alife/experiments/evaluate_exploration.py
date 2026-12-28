"""Reassign exploration timing between complete lives and transfer to new bodies."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from alife.analysis import exploration as a
from alife.experiments import exploration as e
from alife.experiments import routes
from alife.experiments.route_trials import RouteTrials
from alife.habitats.routes import SPACES

OUT = Path("runs/exploration/evaluation")
BOOT = 617201
PRIMARY = "plane.distinct.own-shift.late_reserve"


def settings(seed, root, design, *, policies):
    encoder = seed - e.OFFSET
    return {
        "seed": seed,
        "encoder": hashlib.sha256(
            (root / f"{encoder}.json.gz").read_bytes()
        ).hexdigest(),
        "policy": hashlib.sha256(
            (policies / f"{seed}.json.gz").read_bytes()
        ).hexdigest(),
        "design": asdict(design),
        "textures": a.f.TEXTURES,
        "fixed": a.FIXED,
        "bodies": {
            k: v["seed"] + 410000 for k, v in routes.settings(encoder)["spaces"].items()
        },
    }


def read(root, seed, *, policies, fit):
    mixture, model = routes.read(root, seed - e.OFFSET)
    regulator = e.read(seed, root=root, policies=policies, fit=fit)
    return mixture, (model, regulator)


def generate(models, mixture, design, cfg, device, *, capture=0):
    model, regulator = models
    return {
        k: a.sample(
            model,
            mixture,
            regulator,
            space,
            cfg["bodies"][k],
            design=design,
            device=device,
            capture=capture,
        )
        for k, space in SPACES.items()
    }


def verify(data, design):
    if data.keys() != SPACES.keys():
        raise ValueError("Missing transfer body")
    results = {}
    for k, space in SPACES.items():
        check = a.inspect(data[k], space, design)
        results.update({k + "." + t: row for t, row in check.items()})
    return a.contrasts(results)


def experiment(policies=e.POLICIES, fit=e.learn.FIT):
    return RouteTrials(
        OUT,
        a.DESIGN,
        BOOT,
        (
            PRIMARY,
            "plane.distinct.own-best.late_reserve",
            "plane.distinct.own.late_reserve",
            "all.own-shift.late_reserve",
        ),
        partial(settings, policies=policies),
        generate,
        verify,
        seeds=e.SEEDS,
        development=1,
        read=partial(read, policies=policies, fit=fit),
    )


if __name__ == "__main__":
    parser = experiment().parser(__doc__)
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--policies", type=Path, default=e.POLICIES)
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    experiment(args.pop("policies")).study(**args)
