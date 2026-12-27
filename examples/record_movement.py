"""Record real, matched engine trajectories for the two-panel inspector."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.movement import kinematics
from alife.analysis.recording import comparison, observe, save
from alife.experiments.collective import SEEDS, read, simulation

ROOT = Path("results/collective/search")
VIEWS = {
    "free": ("intact", False, "No attacker"),
    "pursued": ("intact", True, "Nonlethal pursuit"),
    "scrambled": ("scrambled", False, "Randomized visible velocities"),
    "transparent": ("transparent", False, "Peers hidden"),
}


@torch.no_grad()
def clip(arena, search, weights, mode, seed, steps):
    sim = simulation(arena, weights[None], search.hidden, eye=mode)
    state = sim.start(1, seed=seed)
    frames = []
    for _ in range(steps):
        b = state.groups["cohort"].body
        m = kinematics(arena.box, b["position"], b["velocity"])
        step = sim(state)
        r = step.records["cohort"]
        markers = []
        if arena.threat:
            fields = state.fields
            markers = [
                [
                    *fields["surfaces.position"][0, 0].tolist(),
                    arena.hazard_radius,
                    fields["facing"][0].item(),
                ]
            ]
        frames.append(
            observe(
                state,
                "cohort",
                0,
                [
                    m[k][0]
                    for k in ("polarization", "nearest_distance", "nearest_alignment")
                ],
                properties=(r.actions["turn"], r.observations["present"].sum(-1)),
                markers=markers,
            )
        )
        state = step.state
    return frames


def record(root, training_seed, view, *, seed=15541, steps=193):
    mode, threat, label = VIEWS[view]
    sides = []
    for name, title in [
        ("direct", "Direct strikes"),
        ("interference", "Target interference"),
    ]:
        arena, search, w = read(root / f"{name}-intact-{training_seed}.json")
        arena = replace(arena, threat=threat, lethal=False)
        sides.append((title, clip(arena, search, w, mode, seed, steps)))
    return comparison(
        f"{label} · Fit {training_seed}",
        *sides,
        extent=arena.box.lengths,
        periodic=True,
        metrics=("Polarization", "Nearest distance", "Nearest alignment"),
        properties=("Motor request", "Occupied rays"),
        note=f"One paired CPU recording, world seed {seed}. Both groups start from identical positions and headings. "
        "The panel names refer to selection history. No individuals are removed in these recordings.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/movement.json"))
    p.add_argument("--fit", type=int, default=SEEDS[0])
    p.add_argument("--seed", type=int, default=15541)
    p.add_argument("--view", choices=tuple(VIEWS), default="free")
    p.add_argument("--catalog", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.catalog:
        save(args.out, record(args.root, args.fit, args.view, seed=args.seed))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    items = []
    for view in VIEWS:
        # Without any visible surface, the steering policy always outputs zero.
        for training in SEEDS[:1] if view == "transparent" else SEEDS:
            entry = record(args.root, training, view, seed=args.seed)
            filename = f"{view}-{training}.json"
            save(args.out / filename, entry)
            items.append({"title": entry["name"], "file": filename})
            print(filename, flush=True)
    catalog = args.out / "catalog.json"
    if catalog.exists():
        items.extend([r for r in json.loads(catalog.read_text()) if r.get("group")])
    catalog.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
