"""Can changing available supply during training help on open ground?"""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import torch

from alife.analysis import homing as a
from alife.experiments import evaluate_odometry as prior
from alife.experiments import homing as e
from alife.experiments.route_trials import RouteTrials
from alife.habitats.wayfinding import SPACES

OUT = Path("runs/homing/evaluation")
BOOT = 857201
PRIMARY = "plane.fixed-repeated.nearest.intact.late_reserve"


def settings(seed, root, design, *, policies, baseline):
    cfg = prior.settings(seed, root, design, policies=baseline)
    return {
        **{k: cfg[k] for k in ("seed", "encoder", "scale", "terrains", "design")},
        "models": {
            "repeated": cfg["policy"],
            "fixed": hashlib.sha256(
                (policies / f"{seed}.json.gz").read_bytes()
            ).hexdigest(),
        },
        "supply": list(a.SUPPLY),
        "arms": list(a.tiles.ARMS),
        "motion_error": a.NOISE,
        "bodies": {"plane": seed + 640000, "volume": seed + 650000},
    }


def read(root, seed, *, policies, baseline, fit):
    mixture, (model, repeated) = prior.read(root, seed, policies=baseline, fit=fit)
    fixed = e.read(seed, root=root, policies=policies, fit=fit)
    return mixture, (model, {"fixed": fixed, "repeated": repeated})


def generate(models, mixture, design, cfg, device, *, capture=0):
    encoder, brains = models
    return {
        k: a.sample(
            encoder,
            mixture,
            brains,
            space,
            cfg["bodies"][k],
            design=design,
            device=device,
            capture=capture,
        )
        for k, space in SPACES.items()
    }


def verify(data, design):
    if set(data) != set(SPACES):
        raise ValueError("Missing transfer body")
    return {
        f"{k}.{name}": x
        for k, space in SPACES.items()
        for name, x in a.inspect(data[k], space, design).items()
    }


def experiment(policies=e.POLICIES, baseline=e.prior.POLICIES, fit=e.FITS.fit):
    return RouteTrials(
        OUT,
        a.DESIGN,
        BOOT,
        (
            PRIMARY,
            "plane.fixed.nearest.intact.late_reserve",
            "plane.repeated.nearest.intact.late_reserve",
            "plane.fixed.nearest.intact.found",
            "volume.fixed-repeated.nearest.intact.late_reserve",
        ),
        partial(settings, policies=policies, baseline=baseline),
        generate,
        verify,
        seeds=e.SEEDS,
        development=1,
        read=partial(read, policies=policies, baseline=baseline, fit=fit),
    )


if __name__ == "__main__":
    parser = experiment().parser(__doc__)
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--policies", type=Path, default=e.POLICIES)
    parser.add_argument("--baseline", type=Path, default=e.prior.POLICIES)
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    experiment(args.pop("policies"), args.pop("baseline")).study(**args)
