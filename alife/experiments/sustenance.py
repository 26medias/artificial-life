"""Learn which memory helps the body maintain its reserves over a life."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from alife.analysis import sustenance as a
from alife.experiments import routes
from alife.experiments.route_trials import RouteTrials
from alife.habitats.routes import SPACES
from alife.neural.sustenance import RATES

OUT = Path("runs/sustenance")
BOOT, OFFSET = 507201, 300000
PRIMARY = "all.learn-uniform.late_reserve"


def settings(seed, root, design):
    return {
        "seed": seed,
        "source": hashlib.sha256((root / f"{seed}.json.gz").read_bytes()).hexdigest(),
        "design": asdict(design),
        "spec": asdict(a.r.SPEC),
        "rates": asdict(RATES),
        "levels": a.LEVELS,
        "arms": list(a.ARMS),
        "textures": a.f.TEXTURES,
        "bodies": {
            k: v["seed"] + OFFSET for k, v in routes.settings(seed)["spaces"].items()
        },
    }


def generate(model, mixture, design, cfg, device, *, capture=0):
    return {
        k: a.sample(
            model,
            mixture,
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
        raise ValueError("Missing feeding habitat")
    reports = {}
    for kind, space in SPACES.items():
        rows = a.inspect(data[kind], space, design)
        reports.update({kind + "." + texture: row for texture, row in rows.items()})
    return a.contrasts(reports)


EXPERIMENT = RouteTrials(
    OUT,
    a.DESIGN,
    BOOT,
    (
        "all.learn.late_reserve",
        PRIMARY,
        "all.learn-best32.late_reserve",
        "all.keep-erase.reserve",
    ),
    settings,
    generate,
    verify,
)
trial = EXPERIMENT.trial
study = EXPERIMENT.study


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = EXPERIMENT.parser(__doc__)
    parser.add_argument("--capture", type=int, default=0)
    study(**vars(parser.parse_args()))
