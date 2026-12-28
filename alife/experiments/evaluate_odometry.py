"""Repeat continuous feeding trials with and without access to movement history."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from alife.analysis import odometry as a
from alife.analysis.exploration import DESIGN
from alife.experiments import odometry as e
from alife.experiments import routes
from alife.experiments.route_trials import RouteTrials
from alife.habitats.wayfinding import SCALE, SPACES

OUT = Path("runs/odometry/evaluation")
BOOT = 827201
PRIMARY = "plane.disturbed.intact-erase.late_reserve"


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
        "scale": SCALE,
        "terrains": {
            k: {**asdict(t), "shape": list(t.shape)} for k, t in SPACES.items()
        },
        "arms": {k: list(v) for k, v in a.ARMS.items()},
        "windows": list(a.WINDOWS),
        "bodies": {"plane": seed + 600000, "volume": seed + 610000},
    }


def read(root, seed, *, policies, fit):
    mixture, model = routes.read(root, seed - e.OFFSET)
    return mixture, (model, e.read(seed, root=root, policies=policies, fit=fit))


def generate(models, mixture, design, cfg, device, *, capture=0):
    model, network = models
    return {
        k: a.sample(
            model,
            mixture,
            network,
            terrain,
            cfg["bodies"][k],
            design=design,
            device=device,
            capture=capture,
        )
        for k, terrain in SPACES.items()
    }


def verify(data, design):
    if set(data) != set(SPACES):
        raise ValueError("Missing motion transfer body")
    results = {}
    for k, t in SPACES.items():
        row = a.inspect(data[k], t, design)
        results.update({k + "." + name: v for name, v in row.items()})
    return results


def experiment(policies=e.POLICIES, fit=e.learn.FIT):
    return RouteTrials(
        OUT,
        DESIGN,
        BOOT,
        (
            PRIMARY,
            "plane.disturbed.intact.late_reserve",
            "volume.disturbed.intact-erase.late_reserve",
            "volume.disturbed.intact.late_reserve",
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
