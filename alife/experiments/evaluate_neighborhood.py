"""Test geometry transfer with matched histories on disjoint visual bearings."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from alife.analysis import witness as a
from alife.experiments import neighborhood as e
from alife.experiments.paired_trials import PairedTrials

BOOT = 248201
PRIMARY = "local-point.visible.gap"
OUT = Path("runs/neighborhood/evaluation")
SCENES = {
    **dict.fromkeys(a.h.OPTICS, e.SCENE),
    "delay": replace(e.SCENE, delay=15),
    "coarse": replace(e.SCENE, rays=32),
    "fine": replace(e.SCENE, rays=128),
    "partial": replace(e.SCENE, lateral=0.18),
    "aligned": replace(e.SCENE, lateral=0.0),
    "scrambled": e.SCENE,
}
STRIDES = {"scrambled": 13}


def settings(seed, root, design, *, policies):
    return {
        **a.protocol(design, scenes=SCENES),
        "radii": dict(e.RADII),
        "strides": dict(STRIDES),
        "seed": seed,
        "test": seed + 1000,
        "models": {
            name: hashlib.sha256(
                (policies / name / f"{seed}.json.gz").read_bytes()
            ).hexdigest()
            for name in e.RADII
        },
    }


def read(root, seed, *, policies, fit):
    return e.read(policies, seed, fit=fit)


def generate(brains, design, cfg, device):
    return {
        name: a.sample(
            brain, design, cfg["test"], device, scenes=SCENES, strides=STRIDES
        )
        for name, brain in brains.items()
    }


def verify(records, design):
    if (
        set(records) != set(e.RADII)
        or records["point"]["draw"] != records["local"]["draw"]
    ):
        raise ValueError("Both receptive fields must share the same test draws")
    rows = {}
    shape = torch.Size([2, design.batches * design.worlds])
    for key, data in records.items():
        stats = a.inspect(data, design, scenes=SCENES)
        before, after = (
            a.floats(data[k]["p"], shape) for k in ("visible", "scrambled")
        )
        stats["scramble.maximum"] = (after - before).abs().amax().view(1)
        stats["scramble.average"] = (after - before).abs().mean().view(1)
        rows[key] = stats
    result = {}
    for name, stats in rows.items():
        result.update({name + "." + key: v for key, v in stats.items()})
    for key, local in rows["local"].items():
        result["local-point." + key] = local - rows["point"][key]
    return result


def experiment(policies=e.POLICIES, fit=e.FIT):
    return PairedTrials(
        OUT,
        a.DESIGN,
        BOOT,
        (
            PRIMARY,
            "local.visible.gap",
            "point.visible.gap",
            "local.scrambled.gap",
            "point.scramble.maximum",
            "local.aligned.gap",
        ),
        partial(settings, policies=policies),
        generate,
        verify,
        seeds=e.SEEDS,
        read=partial(read, policies=policies, fit=fit),
        development=1,
    )


if __name__ == "__main__":
    parser = experiment().parser(__doc__)
    parser.add_argument("--policies", type=Path, default=e.POLICIES)
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    experiment(args.pop("policies")).study(**args)
