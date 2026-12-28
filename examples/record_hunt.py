"""Record all bodies, optical measurements and steering contributions."""

import argparse
from pathlib import Path

import torch

from alife.analysis.recording import (
    comparison,
    observe_populations,
    receptor_ring,
    save,
)
from alife.experiments.hunt import REACH, SEEDS, build, habitat, read
from alife.spatial import normalize
from examples.record_contact import update_catalog

ROOT = Path("results/hunt/policies")
GROUPS = ("cohort", "hunter")
DISPLAY = ("Traveler", "Pursuer")
# First seed from 148117 with initial distance > .8 and separated travelers.
SEED = 148141


def snapshot(state, step, arena):
    rows = []
    properties = {}
    for key, reach in zip(GROUPS, (arena.reach, arena.detection), strict=True):
        p = state.groups[key]
        rec = step.records[key]
        eyes = rec.observations
        mask = p.alive[0]
        rows.append(
            torch.stack(
                [
                    rec.signals["votes"][0, mask] * 0.65,
                    eyes["proximity"][0, mask],
                    eyes["present"][0, mask],
                    eyes["material"][0, mask, :, 0],
                    eyes["motion"][0, mask, :, 0],
                    eyes["motion"][0, mask, :, 1],
                ],
                -1,
            )
        )
        properties[key] = (
            rec.actions["turn"],
            eyes["present"].sum(-1),
            torch.full_like(p.body["radius"], reach),
            rec.intents["rotate"],
        )
    votes, near, present, surface, forward, side = torch.cat(rows).unbind(-1)
    rings = (
        receptor_ring("Turn contribution", votes, limits=(-1, 1)),
        receptor_ring("Proximity", near, limits=(0, 1)),
        receptor_ring("Surface detected", present, limits=(0, 1)),
        receptor_ring("Reflectance", surface, limits=(0, 1)),
        receptor_ring("Forward motion", forward, limits=(-0.17, 0.17)),
        receptor_ring("Sideways motion", side, limits=(-0.17, 0.17)),
    )
    p = state.groups["cohort"]
    h = state.groups["hunter"]
    alignment = normalize(p.body["velocity"][0]).sum(0).norm() / p.size[0].clamp_min(1)
    distance = arena.box.displacement(p.body["position"] - h.body["position"])
    closest = distance.norm(dim=-1).masked_fill(~p.alive, torch.inf).min()
    readings = [
        p.size[0],
        alignment,
        closest if p.alive.any() else 0,
        state.fields["recovery"][0],
    ]
    return observe_populations(
        state, GROUPS, 0, readings, properties=properties, rings=rings
    )


def clip(arena, policies, mode, seed, steps):
    sim = build(arena, policies["intact"][None], policies["hunter"][None], eye=mode)
    state = sim.start(1, seed=seed)
    frames = []
    for _ in range(steps + 1):
        step = sim(state)
        frames.append(snapshot(state, step, arena))
        state = step.state
    return frames


@torch.inference_mode()
def record(reach, *, root=ROOT, seed=SEED, fit=SEEDS[0], steps=128):
    arena = habitat(reach)
    policies = read(root, reach, fit)
    left = clip(arena, policies, "intact", seed, steps)
    right = clip(arena, policies, "occluded", seed, steps)
    pair = comparison(
        f"Optical pursuit · {reach.capitalize()} reach",
        ("Ordinary vision", left),
        ("Peer readings masked", right),
        extent=arena.box.lengths,
        periodic=True,
        populations=DISPLAY,
        metrics=("Travelers", "Agreement", "Nearest to pursuer", "Recovery"),
        properties=("Turn", "Hits", "Reach", "Rotation"),
        optics={"proximity": 1, "present": 2, "reach": 2},
        note="The pursuer sees normally on both sides. On the right, travelers cannot see one another but still block each other’s view. Select a body to see its own readings.",
    )
    landmarks = [[0, "First choices"]]
    for side, frames in [("Left", left), ("Right", right)]:
        first = next((f for f in frames if f.metrics[0] < arena.count), None)
        if first:
            landmarks.append([first.tick, side + " first loss"])
    pair.update(
        focusBody=1,
        startTick=next((f.tick for f in left if f.bodies[-1][6] >= 2), 0),
        landmarks=landmarks,
        guide=[
            f"Both panels start with the same neural weights, positions, headings and motor noise. One CPU trial with fit {fit} and world seed {seed}.",
            "Each body has 24 rays. A solid segment ends where the ray detected a surface. Dotted lines mean no reading. A masked ray may look blank while a body blocks the view.",
            "Each ray contributes to the turn. Sum the contributions and apply tanh to obtain the motor request. Multiply by the turn limit to get rotation in radians, before motor noise.",
            "Bearing zero points ahead. Positive angles turn clockwise on this display. Forward and sideways motion are relative to the observer. The color range is a display scale. Selected readings retain their measured values.",
            "The metrics refer to the whole scene. Agreement uses the surviving travelers. Nearest distance is measured from the pursuer to the closest traveler, or zero if none remain. Recovery counts ticks until the next possible capture.",
        ],
    )
    return pair


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/optics"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--fit", type=int, default=SEEDS[0])
    args = p.parse_args()
    items = []
    for reach in REACH:
        pair = record(reach, root=args.root, seed=args.seed, fit=args.fit)
        name = f"optics-{reach}.json"
        save(args.out / name, pair)
        items.append({"title": pair["name"], "file": name, "group": "Optical pursuit"})
        print(name, pair["startTick"], pair["landmarks"], flush=True)
    update_catalog(args.out, items, "optics-")
