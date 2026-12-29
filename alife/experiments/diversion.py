"""Do unexpected needs redirect a freely moving creature?"""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from alife.analysis import diversion as a
from alife.experiments import heading as h
from alife.experiments import homing as pilot
from alife.experiments.route_trials import ROOT, RouteTrials
from alife.habitats.wayfinding import SPACES

OUT = Path("runs/diversion")
SEEDS = (pilot.SEEDS[0], *h.SEEDS)
BOOT = 897201
PRIMARY = "plane.intact.score"


def select(seed, root, policies, pilot_root, pilot_policies):
    if seed == SEEDS[0]:
        return pilot.FITS, pilot_root, pilot_policies
    return h.FITS, root, policies


def settings(seed, root, design, **paths):
    fits, sensors, actors = select(seed, root, **paths)

    def digest(folder, number):
        return hashlib.sha256((folder / f"{number}.json.gz").read_bytes()).hexdigest()

    return {
        "seed": seed,
        "encoder": digest(sensors, seed - fits.offset),
        "policy": digest(actors, seed),
        "design": asdict(design),
        "terrain": {
            k: {**asdict(t), "shape": list(t.shape)} for k, t in SPACES.items()
        },
        "supply": "nearest_at_birth",
        "bodies": {"plane": seed + 760000, "volume": seed + 770000},
        "motion_error": a.o.NOISE,
        "arms": [list(pair) for pair in a.ARMS],
    }


def read(root, seed, *, fit, **paths):
    fits, sensors, actors = select(seed, root, **paths)
    mix, eye = fits.read_sensor(sensors, seed - fits.offset)
    actor = fits.read(seed, root=sensors, policies=actors, fit=fit)
    return mix, (eye, actor)


def generate(models, mixture, design, cfg, device, *, capture=0):
    eye, policy = models
    return {
        k: a.sample(
            eye,
            mixture,
            policy,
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
        raise ValueError("Require both bodies")
    out = {}
    for k, terrain in SPACES.items():
        row = a.summarize(a.reconstruct(data[k], terrain, design))
        out.update({f"{k}.{name}": v for name, v in row.items()})
    return out


def experiment(
    *,
    policies=h.POLICIES,
    pilot_root=ROOT,
    pilot_policies=pilot.POLICIES,
    fit=h.FITS.fit,
):
    paths = {
        "policies": policies,
        "pilot_root": pilot_root,
        "pilot_policies": pilot_policies,
    }
    return RouteTrials(
        OUT,
        a.DESIGN,
        BOOT,
        tuple(
            f"{k}.{metric}"
            for k in SPACES
            for metric in ("eligible", "intact.all", "background")
        ),
        partial(settings, **paths),
        generate,
        verify,
        seeds=SEEDS,
        development=1,
        root=h.ROOT,
        read=partial(read, fit=fit, **paths),
    )


if __name__ == "__main__":
    parser = experiment().parser(__doc__)
    parser.add_argument("--policies", type=Path, default=h.POLICIES)
    parser.add_argument("--pilot-root", type=Path, default=ROOT)
    parser.add_argument("--pilot-policies", type=Path, default=pilot.POLICIES)
    parser.add_argument("--capture", type=int, default=0)
    args = vars(parser.parse_args())
    options = {k: args.pop(k) for k in ("policies", "pilot_root", "pilot_policies")}
    torch.set_num_threads(1)
    experiment(**options).study(**args)
