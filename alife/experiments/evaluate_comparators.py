"""Compare four controller families given the same observations and experience."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import torch

from alife.analysis import comparators as a
from alife.experiments import comparators as e
from alife.experiments import evaluate_homing as prior
from alife.experiments.route_trials import RouteTrials

OUT = Path("runs/comparators/evaluation")
BOOT = 877201
COUNT = 512
PRIMARY = "nearest.fixed.structured-recurrent.late_reserve"


class ComparisonTrials(RouteTrials):
    def trial(self, seed, out, *, design=None, count=COUNT, **options):
        # Regenerate the two guided histories even on a read-only audit.
        assay = a.plan(
            seed,
            self.design if design is None else design,
            count,
            options.get("audit", False),
        )
        return super().trial(seed, out, design=assay, **options)


def settings(seed, root, assay, *, policies, fixed, repeated):
    base = prior.settings(seed, root, assay.free, policies=fixed, baseline=repeated)
    models = {f"{g}.structured": digest for g, digest in base["models"].items()}
    for family in e.FAMILIES:
        for ground in e.GROUNDS:
            model = policies / f"{family}-{ground}" / f"{seed}.json.gz"
            models[f"{ground}.{family}"] = hashlib.sha256(
                model.read_bytes()
            ).hexdigest()
    return {
        **{
            k: base[k]
            for k in ("seed", "encoder", "scale", "design", "supply", "motion_error")
        },
        "terrain": base["terrains"]["plane"],
        "models": models,
        "birth": seed + 730000,
        "probes": {
            name: {
                "seed": seed + a.PROBES[name],
                "count": len(cases),
                "host": hashlib.sha256(repr(cases).encode()).hexdigest(),
            }
            for name, cases in assay.probes.items()
        },
        "moves": a.sites.p.MOVES,
        "radius": a.sites.p.RADIUS,
        "arms": list(a.ARMS),
        "copies": [list(x) for x in a.sites.COPIES],
    }


def read(root, seed, *, policies, fixed, repeated, fit):
    mix, (eye, controls) = prior.read(
        root, seed, policies=fixed, baseline=repeated, fit=fit
    )
    actors = {}
    for ground in e.GROUNDS:
        for family in e.ALL:
            if family == "structured":
                net = controls[ground]
            else:
                net = e.trainer(family, ground).read(
                    seed, root=root, policies=policies / f"{family}-{ground}", fit=fit
                )
            actors[f"{ground}.{family}"] = e.controller(family)(eye, net, 4, 2)
    actors["uniform"] = e.MotionController(
        eye, controls["fixed"], 4, 2, condition="uniform"
    )
    return mix, actors


def experiment(
    policies=e.POLICIES,
    fixed=e.homing.POLICIES,
    repeated=e.homing.prior.POLICIES,
    fit=e.homing.FITS.fit,
):
    paths = {"policies": policies, "fixed": fixed, "repeated": repeated}
    return ComparisonTrials(
        OUT,
        a.h.DESIGN,
        BOOT,
        (
            PRIMARY,
            *(f"nearest.fixed.{f}.late_reserve" for f in e.ALL),
            "opposite.fixed.structured.intact.score",
        ),
        partial(settings, **paths),
        a.sample,
        partial(a.inspect, families=e.ALL),
        seeds=e.SEEDS,
        development=1,
        read=partial(read, fit=fit, **paths),
    )


if __name__ == "__main__":
    parser = experiment().parser(__doc__)
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--policies", type=Path, default=e.POLICIES)
    parser.add_argument("--fixed", type=Path, default=e.homing.POLICIES)
    parser.add_argument("--repeated", type=Path, default=e.homing.prior.POLICIES)
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    paths = {k: args.pop(k) for k in ("policies", "fixed", "repeated")}
    experiment(**paths).study(**args)
