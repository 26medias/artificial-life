"""Record two histories of descendants consuming a shared, renewable stock."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.recording import (
    comparison,
    observe,
    population_rows,
    save,
    scalar_field,
)
from alife.experiments.grazing import ARENA, SEEDS
from alife.experiments.succession import LIFE, SCHEDULE, community, pair, pedigree
from examples.record_contact import update_catalog
from examples.record_grazing import ROOT

WORLD = 151117


def census_frame(state):
    pop = state.groups["cohort"]
    b = pop.body
    data = pedigree(pop)
    field = state.fields["surface"][0, ..., 0]
    frame = observe(
        state,
        "cohort",
        0,
        (*data["count"][0], data["founders"][0].sum(), field.mean()),
        properties=(
            pop.age,
            pop.parent,
            pop.generation,
            pop.genes["family"],
            b["energy"],
            b["lifespan"],
        ),
        layer=scalar_field("Remaining stock", field, limits=(0, 1)),
    )
    labels = (~pop.genes["sighted"][0, pop.alive[0]]).long().tolist()
    rows = population_rows(frame.bodies, labels, 2, parent_property=1)
    return replace(frame, bodies=rows)


def clip(policies, limited, seed, steps):
    engine = community(*policies, LIFE.founders // 2, limited=limited)
    state = engine.start(1, seed=seed)
    frames = [census_frame(state)]
    for i in range(1, steps + 1):
        state = engine(state).state
        if i % 4 == 0:
            frames.append(census_frame(state))
    return frames


@torch.inference_mode()
def record(*, root=ROOT, fit=SEEDS[0], seed=WORLD, steps=SCHEDULE[-1]):
    if steps < 4 or steps % 4:
        raise ValueError("Use a positive multiple of four steps")
    policies = pair(root, fit)
    panels = comparison(
        "Which families remain?",
        ("Discard excess", clip(policies, False, seed, steps)),
        ("Leave excess in place", clip(policies, True, seed, steps)),
        periodic=True,
        extent=ARENA.box.lengths,
        metrics=("Sighted", "Ground only", "Families", "Mean stock"),
        populations=("Sighted", "Ground only"),
        properties=("Age", "Parent", "Generation", "Founder", "Energy", "Lifespan"),
        note="Fourteen founders share a surface. A full body either discards the material it cannot store or leaves it at the same spot. Pink bodies sense the ground only. Teal and orange bodies also have vision.",
    )
    panels.update(
        parentProperty=1,
        startTick=min(384, steps),
        landmarks=[
            [t, name]
            for t, name in [
                (0, "Founders"),
                (384, "Early census"),
                (960, "Past founder lifespans"),
                (1536, "Later census"),
                (2304, "End"),
            ]
            if t <= steps
        ],
        guide=[
            f"One matched CPU trial, seed {seed}, with two controllers selected separately for survival (fit {fit}). Each offspring inherits its parent's controller and sensory type. No one can see a family label.",
            "Only the founders correspond across panels. Later numbers indicate the order of births in each world. Select a body to follow relatives within that panel. Frames are four ticks apart, so a birth or death can occur between them.",
            "A family remains as long as its founder or any descendant is alive. Founder numbers identify the 14 original bodies. Generation zero indicates a founder. A parent pays 1.28 units from its own reserves to produce one offspring. There is space for 24 bodies.",
            "The map shows the stock before the next move. A body can sense only its local surroundings. Stock continues to renew after the last death. No immigrants can arrive.",
        ],
    )
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/succession-view"))
    parser.add_argument("--fit", type=int, default=SEEDS[0])
    parser.add_argument("--seed", type=int, default=WORLD)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = record(seed=args.seed, fit=args.fit)
    name = "succession-mixed.json"
    save(args.out / name, data)
    update_catalog(
        args.out,
        [{"file": name, "title": data["name"], "group": "Changing surfaces"}],
        "succession-",
    )
    for panel in data["panels"]:
        print(panel["title"], [(t, m) for t, m, *_ in panel["frames"] if t in SCHEDULE])
