"""Compare what moves over a covered and a bare surface on a CPU."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.movement import kinematics
from alife.analysis.recording import (
    comparison,
    observe,
    receptor_ring,
    save,
    scalar_field,
)
from alife.experiments.grazing import ARENA, BARE, GROUND, LAYER, SEEDS, build, read
from examples.record_contact import update_catalog

ROOT = Path("results/grazing/policies")
WORLD = 150167


def clip(w, cover, seed, steps):
    """Measure the previous surface and upcoming motor action at each tick."""
    arena = replace(ARENA, lethal=False)
    engine = build(w[None], arena=arena, cover=cover)
    state = engine.start(1, seed=seed)
    frames = []
    last = torch.zeros_like(state.groups["cohort"].body["energy"])
    for _ in range(steps + 1):
        p = state.groups["cohort"]
        b = p.body
        step = engine(state)
        r = step.records["cohort"]
        geometry = kinematics(arena.box, b["position"], b["velocity"])
        samples = r.observations["samples"][0]
        stock = scalar_field(
            "Remaining stock",
            state.fields["surface"][0, ..., 0],
            limits=(0, 1),
            samples=samples[..., 0],
            span=GROUND.span,
            center=False,
            relative=True,
        )
        rings = (
            receptor_ring("Access", samples[..., 1], limits=(0, 1), relative=True),
            receptor_ring(
                "Turn contribution",
                r.signals["votes"][0] * 0.65,
                limits=(-1, 1),
                relative=True,
            ),
            receptor_ring(
                "Proximity",
                r.observations["proximity"][0],
                limits=(0, 1),
                relative=True,
            ),
        )
        frames.append(
            observe(
                state,
                "cohort",
                0,
                (
                    geometry["polarization"][0],
                    geometry["nearest_distance"][0],
                    geometry["largest_component"][0],
                    last.mean(),
                ),
                properties=(
                    b["energy"],
                    last,
                    r.actions["turn"],
                    r.observations["present"].sum(-1),
                ),
                layer=stock,
                rings=rings,
            )
        )
        state = step.state
        last = r.events["received"]
    return frames


@torch.inference_mode()
def record(*, root=ROOT, fit=SEEDS[0], seed=WORLD, steps=192):
    w = read(root, fit)["intake"]
    pair = comparison(
        "One controller on two surfaces",
        ("Covered ground", clip(w, LAYER, seed, steps)),
        ("Bare ground", clip(w, BARE, seed, steps)),
        periodic=True,
        extent=ARENA.box.lengths,
        metrics=("Agreement", "Nearest distance", "Connected", "Last intake"),
        properties=("Energy", "Last intake", "Turn", "Visible rays"),
        note="The same 14 bodies start in the same locations with the same motor noise. They must expose the stock on the left. On the right, every cell is already open.",
    )
    pair.update(
        focusBody=0,
        startTick=min(96, steps),
        landmarks=[
            [x, label]
            for x, label in [
                (0, "First readings"),
                (96, "Measurement starts"),
                (192, "Last frame"),
            ]
            if x <= steps
        ],
        guide=[
            f"One CPU recording, seed {seed}, using the first controller selected for total intake on covered ground (fit {fit}). All bodies remain present even if their energy reaches zero.",
            "The map shows material in each cell. The small dots around the selected body are its readings, interpolated at 24 locations. Choose Remaining stock samples or Access and pick a bearing. Zero degrees points ahead.",
            "Agreement is the magnitude of the group’s mean unit heading. Nearest distance averages each body’s distance to its closest neighbor. Connected gives the share in the largest group linked by gaps below .65.",
            "Each frame shows the outcome of the previous step and the upcoming turn. Last intake is zero before the first move. The surface changes after the move. Empty optical rays can still carry ground information.",
        ],
    )
    return pair


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/grazing-view"))
    p.add_argument("--fit", type=int, default=SEEDS[0])
    p.add_argument("--seed", type=int, default=WORLD)
    args = p.parse_args()
    pair = record(seed=args.seed, fit=args.fit)
    name = "grazing-transfer.json"
    save(args.out / name, pair)
    update_catalog(
        args.out,
        [{"file": name, "title": pair["name"], "group": "Changing surfaces"}],
        "grazing-",
    )
    for panel in pair["panels"]:
        print(panel["title"], panel["frames"][pair["startTick"]][1])
