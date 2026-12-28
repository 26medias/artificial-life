"""Transfer a frozen exploration policy to two continuous movement systems."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from alife.analysis import wayfinding as a
from alife.analysis.exploration import DESIGN
from alife.experiments import evaluate_exploration as prior
from alife.experiments import exploration as e
from alife.experiments.route_trials import RouteTrials
from alife.habitats.wayfinding import SCALE, SPACES

OUT = Path("runs/wayfinding")
BOOT = 717201
PRIMARY = "plane.disturbed.own-translated.late_reserve"


def settings(seed, root, design, *, policies):
    common = prior.settings(seed, root, design, policies=policies)
    terrains = {k: {**asdict(t), "shape": list(t.shape)} for k, t in SPACES.items()}
    return {
        **{k: common[k] for k in ("seed", "encoder", "policy", "design", "fixed")},
        "scale": SCALE,
        "terrains": terrains,
        "bodies": {"plane": seed + 500000, "volume": seed + 510000},
    }


def generate(models, mixture, design, cfg, device, *, capture=0):
    model, regulator = models
    return {
        k: a.sample(
            model,
            mixture,
            regulator,
            terrain,
            cfg["bodies"][k],
            design=design,
            device=device,
            capture=capture,
        )
        for k, terrain in SPACES.items()
    }


def verify(data, design):
    if data.keys() != SPACES.keys():
        raise ValueError("Missing terrain")
    results = {}
    for k, terrain in SPACES.items():
        rows = a.inspect(data[k], terrain, design)
        results.update({k + "." + mode: row for mode, row in rows.items()})
    return a.contrasts(results)


def experiment(policies=e.POLICIES, fit=e.learn.FIT):
    return RouteTrials(
        OUT,
        DESIGN,
        BOOT,
        (
            PRIMARY,
            "plane.disturbed.own.late_reserve",
            "volume.disturbed.own-translated.late_reserve",
            "all.own-best.late_reserve",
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
