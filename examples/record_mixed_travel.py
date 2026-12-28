"""Follow a founding family across two consequences of the same pursuit."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.recording import (
    Frame,
    comparison,
    observe,
    population_rows,
    receptor_ring,
    save,
    scalar_field,
)
from alife.experiments import mixed_travel as m
from examples.record_contact import update_catalog
from examples.record_surface import PRESSURE

SEED = 179301
TYPES = ("Ordinary", "Adapted", "Hunter")
NAME = "mixed-travel.json"


def snapshot(state, step, births):
    cohort = state.groups[m.e.GROUP]
    count = m.s.pedigree(cohort)
    metrics = [*count["count"][0].tolist(), int(count["founders"][0].sum()), births]
    rows, readings = [], []
    for key, reach in ((m.e.GROUP, m.p.ARENA.reach), ("hunter", m.p.ARENA.detection)):
        group = state.groups[key]
        active = group.alive[0]
        record = step.records[key]
        image = record.observations
        empty = torch.full_like(group.uid, -1)
        data = observe(
            state,
            key,
            0,
            (),
            properties=(
                group.age,
                group.parent,
                group.generation,
                group.genes.get("family", empty),
                group.body.get("energy", empty),
                record.actions["turn"],
                torch.full_like(group.body["radius"], reach),
            ),
        )
        labels = (
            (~group.genes["label"][0, active]).long().tolist()
            if key == m.e.GROUP
            else [2] * len(data.bodies)
        )
        rows.extend(population_rows(data.bodies, labels, len(TYPES), parent_property=1))
        readings.append(
            torch.stack(
                (
                    image["proximity"][0, active],
                    image["present"][0, active],
                    image["material"][0, active, :, 0],
                    0.65 * record.signals["votes"][0, active],
                ),
                -1,
            )
        )
    near, present, material, votes = torch.cat(readings).unbind(-1)
    rings = tuple(
        receptor_ring(name, x, limits=limits, relative=True)
        for name, x, limits in (
            ("Proximity", near, (0, 1)),
            ("Surface detected", present, (0, 1)),
            ("Reflectance", material, (0, 1)),
            ("Turn contribution", votes, (-1, 1)),
        )
    )
    field = scalar_field(
        "Remaining stock", state.fields["surface"][0, ..., 0], limits=(0, 1)
    )
    return Frame(state.tick, metrics, rows, [], field, rings)


def clip(weights, hunter, stage, seed, steps):
    engine = m.build(weights, hunter, m.matches()["adapted"], stage)
    state = engine.start(1, seed=seed)
    frames = []
    births = 0
    for _ in range(steps + 1):
        step = engine(state)
        frames.append(snapshot(state, step, births))
        births += int(step.records[m.e.GROUP].newborn.sum())
        state = step.state
    return frames


@torch.inference_mode()
def record(*, root=PRESSURE, fit=m.p.SEEDS[0], seed=SEED, steps=256):
    if type(steps) is not int or steps < 1:
        raise ValueError("Choose a positive number of steps")
    weights, targets, _ = m.e.controllers(fit, root)
    panels = comparison(
        "One founder, two futures",
        *[
            (title, clip(weights, targets["short"], stage, seed, steps))
            for title, stage in (
                ("Lethal contact", "lethal"),
                ("Harmless contact", "harmless"),
            )
        ],
        extent=m.p.ARENA.box.lengths,
        periodic=True,
        populations=TYPES,
        metrics=("Ordinary", "Adapted", "Families", "Births"),
        properties=(
            "Age",
            "Parent",
            "Generation",
            "Founder",
            "Energy",
            "Turn",
            "Reach",
        ),
        optics={"proximity": 0, "present": 1, "reach": 6},
        note="Start with the same 14 founders. Contact kills on the left. On the right the hunter still chases and recovers after contact. Both populations can run out of food.",
    )
    panels.update(
        parentProperty=1,
        guide=[
            f"Extra CPU world {seed} with controllers from search {fit}. Only founders and the hunter have corresponding identities on both sides. Later numbers follow birth order within each panel.",
            "Ordinary bodies can see each other. Pink bodies use a different controller selected with peer images blocked. All can see the purple hunter. Select any body to inspect its own view.",
            "A family remains while the founder or a descendant lives. Each birth transfers 1.28 energy from the parent. The hunter has no food reserve or founding family. A value of −1 marks those missing readings.",
            "The map shows stock available before the next movement. Rays show local optical returns. The small bodies also sample nearby ground. A ray’s turn contribution includes those ground readings.",
        ],
    )
    if fit == m.p.SEEDS[0] and seed == SEED:
        panels.update(
            focusBody=5 * len(TYPES),
            startTick=min(45, steps),
            landmarks=[
                [t, label]
                for t, label in (
                    (0, "Founders"),
                    (39, "First contact"),
                    (46, "Founder 5"),
                    (159, "Child 14"),
                    (252, "Grandchild 17"),
                )
                if t <= steps
            ],
        )
        if steps >= 252:
            panels["guide"].insert(
                0,
                "At tick 46 the hunter catches founder 5 on the left. On the right, founder 5 lives to produce offspring 14. Follow that child to its first birth at tick 252.",
            )
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/mixed-view"))
    parser.add_argument("--fit", type=int, choices=m.p.SEEDS, default=m.p.SEEDS[0])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = record(fit=args.fit, seed=args.seed)
    save(args.out / NAME, data)
    update_catalog(
        args.out,
        [{"title": data["name"], "file": NAME, "group": "Changing surfaces"}],
        "mixed-travel.",
    )
    for panel in data["panels"]:
        print(panel["title"], panel["frames"][-1][1])
