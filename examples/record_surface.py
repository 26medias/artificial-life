"""Inspect the link between local motion, steering and changing ground."""

from __future__ import annotations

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
from alife.experiments import abrasion as a
from alife.experiments import pressures as p
from alife.experiments.archive import load
from alife.habitats.abrasion import settle
from alife.spatial import normalize
from examples.record_contact import update_catalog

PRESSURE = Path("results/pressures/policies")
ABRASION = Path("results/abrasion/policies")
OPTICS = {"present": 2, "proximity": 1, "reach": 2}


def measures(record, field, span):
    readings = record.observations
    samples = readings["samples"][0]
    layer = scalar_field(
        "Open ground",
        field[0, ..., 1],
        limits=(0, 1),
        samples=samples[..., 1],
        span=span,
        center=False,
        relative=True,
    )
    rings = tuple(
        receptor_ring(name, x, limits=limits, relative=True)
        for name, x, limits in (
            ("Turn contribution", 0.65 * record.signals["votes"][0], (-1, 1)),
            ("Proximity", readings["proximity"][0], (0, 1)),
            ("Surface detected", readings["present"][0], (0, 1)),
            ("Forward motion", readings["motion"][0, ..., 0], (-0.15, 0.15)),
            ("Sideways motion", readings["motion"][0, ..., 1], (-0.15, 0.15)),
            ("Stock", samples[..., 0], (0, 1)),
        )
    )
    return {"layer": layer, "rings": rings}


def travel(weights, eye, seed, steps):
    arena = replace(p.ARENA, threat=False, lethal=False)
    sim = p.g.build(weights[None], arena=arena, eye=eye)
    state = sim.start(1, seed=seed)
    history = []
    frames = []
    gain = torch.zeros_like(state.groups["cohort"].uid, dtype=weights.dtype)
    for tick in range(steps + 1):
        step = sim(state)
        body = state.groups["cohort"].body
        r = step.records["cohort"]
        x, v = body["position"], body["velocity"]
        stats = kinematics(arena.box, x, v)
        if tick > 0:
            history.append(normalize(v[0]).mean(0))
        progress = torch.stack(history[-16:]).mean(0).norm() if history else 0.0
        frames.append(
            observe(
                state,
                "cohort",
                0,
                (
                    stats["polarization"][0],
                    stats["nearest_distance"][0],
                    progress,
                    stats["largest_component"][0],
                ),
                properties=(
                    r.actions["turn"],
                    r.observations["present"].sum(-1),
                    torch.full_like(gain, arena.reach),
                    gain,
                ),
                **measures(r, state.fields["surface"], p.g.GROUND.span),
            )
        )
        state = step.state
        gain = r.events["received"]
    return frames


def landmarks(seq, steps):
    return [[i, title] for i, title in seq if i <= steps]


@torch.inference_mode()
def peers(*, root=PRESSURE, seed=175401, fit=p.SEEDS[0], steps=192):
    weights = p.validate(load(root / f"both-{fit}.json"), fit, "both", p.opponent(fit))
    data = comparison(
        "Does travel together depend on seeing peers?",
        ("Visible peers", travel(weights, "intact", seed, steps)),
        ("Hidden peers", travel(weights, "occluded", seed, steps)),
        metrics=("Agreement", "Nearest distance", "Steady travel", "Connected"),
        properties=("Turn", "Visible rays", "Optical range", "Last intake"),
        optics=OPTICS,
        periodic=True,
        extent=p.ARENA.box.lengths,
        note="The same steering network controls all 14 bodies. On the right, peers return blank optical readings. Every body can still touch the others and sense their marks on the ground.",
    )
    data.update(
        startTick=min(97, steps),
        focusBody=0,
        landmarks=landmarks(
            [
                (0, "Shared start"),
                (16, "Full travel window"),
                (97, "First measurement"),
                (192, "Last frame"),
            ],
            steps,
        ),
        guide=[
            f"One extra CPU world, seed {seed}, with the first controller selected for time alive under hunger and pursuit (fit {fit}). The hunter is absent and all bodies stay alive. Both sides receive the same motor noise.",
            "Agreement measures how closely the 14 headings align. Nearest distance averages each body's distance to its closest neighbor. Steady travel measures the group’s mean heading vector over the last 16 moves, using available moves at the start.",
            "From tick 97 the study counts frames with agreement above .90, nearest distance below .35 and steady travel above .80. Connected measures the largest share linked through gaps shorter than .65. A stricter test also requires that share to reach .75.",
            "Select one body and compare its upcoming turn and apparent motion along a ray. Choose Full field to inspect the marks left by movement. Opposite edges meet.",
        ],
    )
    return data


def scraping(weights, track, seed, steps):
    sim = a.build(weights[None], track=track)
    state = sim.start(1, seed=seed)
    # Fix the display origin in whole cells at the initial disk location.
    cell = track.side / a.GROUND.cells
    origin = state.fields["surfaces.position"][0, 0]
    shift = ((track.side / 2 - origin) / cell).round().long()
    offset = shift * cell
    frames = []
    alone = state.fields["surface"]
    total = shadow = path = 0.0
    intake = impulse = torch.zeros(1, 1)
    for _ in range(steps + 1):
        step = sim(state)
        r = step.records["subject"]
        f = state.fields
        pop = state.groups["subject"]
        x = (pop.body["position"] + offset) % track.side
        displayed = replace(pop, body={**pop.body, "position": x})
        view = replace(state, groups={"subject": displayed})
        surface = f["surface"].roll(tuple(shift.tolist()), (1, 2))
        pos = (f["surfaces.position"][0, 0] + offset) % track.side
        vel = f["surfaces.velocity"][0, 0]
        frames.append(
            observe(
                view,
                "subject",
                0,
                (total, shadow, path, float(intake[0, 0])),
                properties=(
                    r.actions["turn"],
                    r.observations["present"].sum(-1),
                    torch.full_like(intake, track.reach),
                    impulse,
                ),
                markers=[(*pos, track.disk, torch.atan2(vel[1], vel[0]))],
                **measures(r, surface, a.GROUND.span),
            )
        )

        work = r.events["work"][:, 0].clone()
        work[:, 1] = 0
        alone, baseline = settle(a.COVER, alone, r.events["cells"][:, 0], work)
        intake, impulse = r.events["received"], r.events["impulse"]
        total += float(intake[0, 0])
        shadow += float(baseline[0, 0])
        path += float(r.events["displaced"][0, 0])
        state = step.state
    return frames


@torch.inference_mode()
def disk(*, root=ABRASION, seed=176401, fit=a.SEEDS[0], steps=160):
    weights = a.validate(load(root / f"rough-{fit}.json"), fit, "rough")
    rough, smooth = [
        scraping(weights, a.TRACKS[k], seed, steps) for k in ("rough", "smooth")
    ]
    onset = next((t for t, f in enumerate(rough) if f.metrics[2] > 0), None)
    gain = next((t for t, f in enumerate(rough) if f.metrics[0] > f.metrics[1]), None)
    events = {0: "First readings", steps: "Last frame"}
    if onset is not None:
        events[onset] = "Disk moves"
    if gain is not None:
        events[gain] = "First extra food"
    data = comparison(
        "What did the moving disk add?",
        ("Rough disk", rough),
        ("Smooth disk", smooth),
        metrics=("Total intake", "Without scraping", "Disk travel", "Last intake"),
        properties=("Turn", "Visible rays", "Optical range", "Last impulse"),
        optics=OPTICS,
        periodic=True,
        extent=a.TRACK.box.lengths,
        note="The marked disk moves when pushed. It can expose stock only on the left. The two organisms use the same controller and can respond to the ground as it changes.",
    )
    data.update(
        focusBody=0,
        markerShape="disk",
        initialField=True,
        startTick=gain if gain is not None else 0,
        landmarks=[list(x) for x in sorted(events.items())],
        guide=[
            f"One extra CPU world, seed {seed}. The first rough-object controller (fit {fit}) was selected only for intake. Both copies start at the same location with identical motor noise. The disk has the same appearance and mass on both sides.",
            "Full field shows exposed cells. The periodic view centers on the initial disk position. The two centers always occupy different cells. The organism can consume what a disk helped uncover only on a later visit.",
            "Without scraping replays the path in that panel with just the disk’s work removed. The body still pushes and can expose stock itself. Compare this value with Total intake within each panel.",
            "The right copy also senses the changed ground. Its path can differ from the left copy. The organism receives local measurements. The field map and the running totals are for observers.",
        ],
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/surface-view"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    items = []
    for name, record, group in (
        ("peers", peers, "Collective movement"),
        ("disk", disk, "Changing surfaces"),
    ):
        pair = record()
        filename = f"surface-{name}.json"
        save(args.out / filename, pair)
        items.append({"file": filename, "title": pair["name"], "group": group})
        print(filename, pair["landmarks"])
        for panel in pair["panels"]:
            print(
                panel["title"],
                panel["frames"][pair["startTick"]][1],
                panel["frames"][-1][1],
            )
    update_catalog(args.out, items, "surface-")
