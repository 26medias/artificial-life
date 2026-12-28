"""Record one fixed, paired world for every training seed and cue comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.recording import save
from alife.experiments.approach import Probe, Return
from alife.experiments.conflict import SPEEDS
from alife.experiments.motion import DESIGNS
from alife.experiments.motion import SEEDS as MOTION_SEEDS
from alife.experiments.navigation import SEEDS, read
from alife.habitats.encounters import Passage
from examples.record_contact import encounter, update_catalog

LAWS = {
    "independent": "Each material's effect was drawn independently during training.",
    "clustered": "During training, some worlds had mostly helpful materials and others mostly harmful ones.",
}
KINETIC = {
    "fast": ("calibrated", "fast", "Fast after fast"),
    "slow": ("calibrated", "slow", "Slow after fast"),
    "scale": ("coupled", "fast", "Fast after fast, original scale"),
}


def novel(root, law, fit, *, seed=610259):
    model, meta = read(root / law / f"hybrid-{fit}.json.gz")
    if meta["seed"] != fit or Passage(**meta["world"]).prior != law:
        raise ValueError("Unexpected policy")
    return encounter(
        Probe(1, "cpu", seed=seed),
        model,
        Return(novel=True),
        "intact",
        f"New cue, {law} · Fit {fit}",
        seed,
        detail=LAWS[law]
        + " The second effect is fixed across both branches for this probe.",
    )


def speed(root, condition, fit, *, seed=613301):
    category, test, title = KINETIC[condition]
    model, meta = read(root / f"{category}-{fit}.json.gz")
    cfg = DESIGNS[category]
    if meta["seed"] != fit or Passage(**meta["world"]) != cfg:
        raise ValueError("Unexpected policy")
    p = Probe(1, "cpu", seed=seed, conditioning_speed=SPEEDS["fast"], receptor=cfg)
    # For playback after the decision, preserve the law of the training world.
    # This assignment cannot influence whether the individual makes contact.
    first = p.data.fields["plan.good"]
    p.novel_effect = first if test == "fast" else ~first
    note = (
        f"The first speed was 0.125. The second is {SPEEDS[test]}. "
        "One side of 0.105 helps and the other injures. Which side helps differs between the panels."
    )
    return encounter(
        p,
        model,
        Return(speed=SPEEDS[test], novel=True),
        "intact",
        f"{title} · Fit {fit}",
        seed,
        detail=note,
        kinetic=True,
    )


def catalog(root, out, kind, *, fits=None):
    priors = kind == "priors"
    if not priors and kind != "motion":
        raise ValueError("Unknown study")
    choices = LAWS if priors else KINETIC
    inspect = novel if priors else speed
    seeds = fits or (SEEDS if priors else MOTION_SEEDS)
    label = "Training environments" if priors else "Speed and experience"
    items = []
    for condition in choices:
        for seed in seeds:
            data = inspect(root, condition, seed)
            name = f"{kind}-{condition}-{seed}.json"
            save(out / name, data)
            items.append({"title": data["name"], "file": name, "group": label})
    update_catalog(out, items, kind + "-")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("priors", "motion"))
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/recordings"))
    args = p.parse_args()
    torch.set_num_threads(2)
    catalog(args.root or Path("results") / args.kind / "policies", args.out, args.kind)
