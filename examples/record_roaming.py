"""Show a memory of a harmless material outlasting its local supply."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.recording import (
    comparison,
    observe,
    receptor_ring,
    save,
    scalar_field,
)
from alife.experiments import roaming
from examples.record_contact import update_catalog

SEED = 189301
FIT = 187102
CASE = "limited_anchor"
WORLD = 2
ARMS = ("immediate", "immediate_blocked")


def display(sim, state, step, world):
    pop = state.groups["bodies"]
    b = pop.body
    record = step.records["bodies"]
    active = pop.alive[world]
    sensor = sim.groups["bodies"].sensor
    basis = b["basis"][..., 0, :]
    heading = torch.atan2(basis[..., 1], basis[..., 0])
    view = replace(
        state, groups={"bodies": replace(pop, body={**b, "heading": heading})}
    )
    points = sensor.positions(b)
    available = sim.habitat.grid.sample(
        state.fields["stock"], points, linear=False
    ).squeeze(-1)
    layer = scalar_field(
        "Observer stock",
        state.fields["stock"][world, :, :, 0],
        limits=(0, 5),
        samples=available[world, active],
        span=1.2,
        center=False,
        relative=True,
    )
    recall = record.signals["recall"][world, active]
    p = record.signals["probability"]
    rings = [
        receptor_ring(
            "Opening probability", p[world, active, 1:], limits=(0, 1), relative=True
        ),
        receptor_ring(
            "Recall", recall[..., 0] - recall[..., 1], limits=(-1, 1), relative=True
        ),
        *(
            receptor_ring(f"Band {i + 1}", x, limits=(-1, 1), relative=True)
            for i, x in enumerate(
                record.observations["sites"][world, active].unbind(-1)
            )
        ),
    ]
    cmd = record.actions["intake"]
    e = record.events
    markers = []
    if int(cmd[world, 0]) > 0:
        markers.append([*e["contact"][world, 0], 0.18, 0.0])
    values = [b["energy"], b["integrity"], e["received"], e["damage"]]
    return observe(
        view,
        "bodies",
        world,
        [x[world, 0] for x in values],
        layer=layer,
        rings=rings,
        markers=markers,
        properties=(
            cmd,
            p[..., 0],
            *record.signals["levels"].unbind(-1),
            e["after"][..., 0],
            e["after"][..., 1],
        ),
    )


@torch.inference_mode()
def recording(root=roaming.ROOT):
    brain = roaming.h.read(root, "immediate", FIT)
    panels = []
    visits = []
    causes = []
    for arm in ARMS:
        sim = roaming.engine(brain, CASE, arm)
        state = sim.start(256, seed=SEED)
        frames = []
        visits.append(torch.zeros(256, dtype=torch.long))
        causes.append(torch.zeros(256, dtype=torch.bool))
        for t in range(48):
            active = state.groups["bodies"].alive[:, 0]
            visits[-1] += active
            step = sim(state)
            causes[-1] |= active & (
                step.records["bodies"].events["after"][:, 0, 0] == 0
            )
            if t <= 14:
                frames.append(display(sim, state, step, WORLD))
            state = step.state
        panels.append(frames)
    candidates = (visits[0] > 5) & causes[0] & (visits[1] >= visits[0] + 12)
    if (
        not candidates.any()
        or int(candidates.nonzero()[0, 0]) != WORLD
        or int(visits[0][WORLD]) != 14
        or not state.groups["bodies"].alive[WORLD, 0]
    ):
        raise ValueError("Selected paths have changed")
    item = comparison(
        "When a safe meal runs low",
        ("Recall available", panels[0]),
        ("Recall blocked", panels[1]),
        extent=(8.0, 8.0),
        periodic=True,
        metrics=("Energy", "Integrity", "Intake", "Damage"),
        properties=(
            "Opening",
            "Wait chance",
            "Level 1",
            "Level 2",
            "Next energy",
            "Next integrity",
        ),
        note="Two anchored copies first eat at the same tip. Only the left body can retrieve the outcome. A diamond marks the tip it opens now.",
    )
    item.update(
        startTick=4,
        focusBody=0,
        landmarks=[
            [0, "Start"],
            [3, "First meal"],
            [4, "Different choices"],
            [13, "Last meal on left"],
            [14, "One survivor"],
        ],
        guide=[
            "The map and four dots show stock, which neither controller sees. Each tip can draw up to five units. A quarter of the missing food returns after each step. A cell emptied on the last step supplies just 1.25 units.",
            "Choose any of the six bands for the actual local measurements. Tip 1 is forward. Tips 2, 3 and 4 turn clockwise in 90° steps. Opening 0 means wait. On each side the six bands match throughout the shared life.",
            "Recall is estimated evidence of a harmless meal minus evidence of injury. Both bodies can write a record. Only the left can retrieve it. Energy and integrity precede the decision. The next amounts include intake, a two-unit energy cost, any injury and one unit of repair.",
            "At tick 4, select Opening probability and choose 270° to compare tip 4. The left body keeps selecting that tip, losing 0.75 energy per step. At tick 13 it runs out of energy with full integrity. Values for the absent body at tick 14 are set to zero.",
            "Selected example outside the test sample. In fit 187102, seed 189301, this was the first of 256 worlds where the left body acted more than five times, ran out of energy and the right body acted at least twelve steps longer. The right body survived 48 steps. This clip ends just after the left body dies.",
        ],
    )
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=roaming.ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/roaming-view"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    item = recording(args.root)
    save(args.out / "roaming.json", item)
    update_catalog(
        args.out,
        [
            {
                "file": "roaming.json",
                "title": item["name"],
                "group": "Individual learning",
            }
        ],
        "roaming.json",
    )
    print(f"Saved {item['name']} to {args.out / 'roaming.json'}")
