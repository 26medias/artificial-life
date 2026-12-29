"""Transfer a fitted policy from repeated terrain to a single supply of each type."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from alife.analysis import tiles as a
from alife.experiments import evaluate_odometry as prior
from alife.experiments import odometry as e
from alife.experiments.route_trials import RouteTrials
from alife.habitats.wayfinding import SPACES

OUT = Path("runs/tiles")
BOOT = 847201
PRIMARY = "plane.intact.repeated-nearest.late"


def settings(seed, root, design, *, policies):
    # Preserve the hashes of the two trained networks and terrain parameters.
    cfg = prior.settings(seed, root, design, policies=policies)
    return {k: cfg[k] for k in ("seed", "encoder", "policy", "scale", "terrains")} | {
        "design": asdict(design),
        "arms": list(a.ARMS),
        "branches": list(a.BRANCHES),
        "bodies": {"plane": seed + 620000, "volume": seed + 630000},
    }


def generate(models, mixture, design, cfg, device, *, capture=0):
    encoder, network = models
    return {
        key: a.sample(
            encoder,
            mixture,
            network,
            terrain,
            cfg["bodies"][key],
            design=design,
            device=device,
            capture=capture,
        )
        for key, terrain in SPACES.items()
    }


def verify(data, design):
    if set(data) != set(SPACES):
        raise ValueError("Missing terrain")
    result = {}
    for key, terrain in SPACES.items():
        stats = a.inspect(data[key], terrain, design)
        result.update({key + "." + name: value for name, value in stats.items()})
    return result


def experiment(policies=e.POLICIES, fit=e.learn.FIT):
    return RouteTrials(
        OUT,
        a.DESIGN,
        BOOT,
        (
            PRIMARY,
            "plane.intact.repeated.late",
            "volume.intact.repeated-nearest.late",
            "plane.intact.nearest.missed",
        ),
        partial(settings, policies=policies),
        generate,
        verify,
        seeds=e.SEEDS,
        development=1,
        read=partial(prior.read, policies=policies, fit=fit),
    )


if __name__ == "__main__":
    parser = experiment().parser(__doc__)
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--policies", type=Path, default=e.POLICIES)
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    experiment(args.pop("policies")).study(**args)
