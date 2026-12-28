"""Check first-contact decisions against matched histories of visible injury."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import torch

from alife.analysis import witness as a
from alife.experiments import witness as e
from alife.experiments.paired_trials import PairedTrials

OUT = Path("runs/witness/evaluation")
BOOT = 238201
PRIMARY = "visible.gap"


def settings(seed, root, design, *, policies):
    return {
        **a.protocol(design),
        "seed": seed,
        "test": seed + 1000,
        "policy": hashlib.sha256(
            (policies / f"{seed}.json.gz").read_bytes()
        ).hexdigest(),
    }


def read(root, seed, *, policies, fit):
    return e.read(seed, policies=policies, fit=fit)


def generate(brain, design, cfg, device):
    return a.sample(brain, design, cfg["test"], device)


def experiment(policies=e.POLICIES, fit=e.learn.FIT):
    return PairedTrials(
        OUT,
        a.DESIGN,
        BOOT,
        (
            PRIMARY,
            "visible.safe",
            "visible.harmful",
            "visible.net",
            "unrelated.gap",
            "offset.gap",
        ),
        partial(settings, policies=policies),
        generate,
        a.inspect,
        seeds=e.SEEDS,
        read=partial(read, policies=policies, fit=fit),
        development=1,
    )


if __name__ == "__main__":
    parser = experiment().parser(__doc__)
    parser.add_argument("--policies", type=Path, default=e.POLICIES)
    parser.add_argument("--paired", action="store_true")
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    fit = e.learn.PAIRED if args.pop("paired") else e.learn.FIT
    experiment(args.pop("policies"), fit).study(**args)
