"""Export the first matched life from a fixed inspection seed, including failures."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from alife.analysis.recording import Frame, comparison, rounded, save
from alife.experiments.approach import Probe, Return
from alife.experiments.navigation import SEEDS, read

ROOT = Path("results/navigation/policies")
SCENES = {
    "contact": ("hybrid", "intact", False, "Familiar cue"),
    "novel": ("hybrid", "intact", True, "New cue"),
    "blocked": ("hybrid", "no_recall", False, "Without episode recall"),
    "latent": ("latent", "intact", False, "Unanchored regulation"),
    "recurrent": ("recurrent", "intact", False, "Recurrent reference"),
}


@torch.no_grad()
def record(root, fit, scene, *, seed=610259):
    method, arm, novel, title = SCENES[scene]
    model, info = read(root / f"{method}-{fit}.json.gz")
    if info["method"] != method or info["seed"] != fit:
        raise ValueError("Incorrect policy")
    probe = Probe(1, "cpu", seed=seed)
    return encounter(
        probe, model, Return(novel=novel), arm, f"{title} · Fit {fit}", seed
    )


@torch.no_grad()
def encounter(probe, model, stimulus, arm, name, seed, *, detail="", kinetic=False):
    """Inspect the same paired histories used for scientific measurement."""
    if probe.worlds != 1:
        raise ValueError("Record a single paired world")
    origin = probe.data.fields["plan.origin"][:, 0]
    extent = 2.6
    history = [[], []]

    def xy(x):
        return probe.cfg.box.displacement(x[:, 0] - origin) + extent / 2

    def capture(t, fields, body, obs, decision):
        pos = xy(body["position"])
        surface = xy(fields["surfaces.position"])
        velocity = fields["surfaces.velocity"][:, 0]
        speed = body["velocity"][:, 0].norm(dim=-1)
        action = decision.actions["motor"][:, 0]
        rays = obs["present"].sum(-1)[:, 0]
        heading = torch.atan2(body["velocity"][:, 0, 1], body["velocity"][:, 0, 0])
        signal = decision.signals
        look = torch.nn.functional.normalize(surface - pos, dim=-1)
        motion = signal["logits"][:, 0].softmax(-1) @ probe.course.body.directions
        bearing = (look * motion).sum(-1)
        for i, frames in enumerate(history):
            metrics = [
                body["balance"][i, 0],
                bearing[i] if t >= 14 and rays[i] else 0,
                rays[i],
            ]
            properties = [speed[i], action[i]]
            if model.spec.modular:
                value = signal["recall"][i, 0]
                recall = ((value[:, 0] - value[:, 1]) * signal["attention"][i, 0]).sum()
                properties.extend(
                    [recall, signal["levels"][i, 0, 0], signal["levels"][i, 0, 1]]
                )
            if kinetic:
                if not model.spec.modular or not probe.cfg.measure_speed:
                    raise ValueError(
                        "The kinetic readout requires a speed receptor and fast weights"
                    )
                estimate = signal["estimate"][i, 0]
                response = (
                    (estimate[:, 0] - estimate[:, 1]) * signal["attention"][i, 0]
                ).sum()
                v = velocity[i].norm() if fields["surfaces.active"][i, 0] else 0.0
                properties.extend([response, v])
            actor = [
                0,
                *map(rounded, [*pos[i], probe.cfg.radius, heading[i], *properties]),
            ]
            marks = []
            if fields["surfaces.active"][i, 0]:
                angle = math.atan2(velocity[i, 1].item(), velocity[i, 0].item())
                marks = [
                    [
                        rounded(surface[i, 0]),
                        rounded(surface[i, 1]),
                        probe.cfg.disc,
                        rounded(angle),
                    ]
                ]
            frames.append(Frame(t, list(map(rounded, metrics)), [actor], marks))

    snapshot = probe.histories(model, (8,), intervention=arm, capture=capture)[8]
    probe.run(model, snapshot, stimulus, intervention=arm, capture=capture)
    props = ["Speed", "Motor"]
    guide = [
        "Each panel is a window around the same starting point. The body rests through six steps until contact. A diamond marks a moving surface. A circle indicates no current velocity. A triangle points along the previous movement.",
        "The first contact helps on the left and hurts on the right. After eight empty ticks, a second surface approaches. The two branches share its position, velocity, visible spectrum and sampling draws. The controller starts choosing movement at tick 14.",
        "Balance includes signed contacts and movement costs. Approach is the expected motor direction projected toward the current surface. Positive values indicate approach and negative values indicate withdrawal. The value is set to zero while resting by instruction or when the surface is invisible.",
        "Speed is distance traveled in the last tick. Motor 0 requests rest, and 1 through 8 are equally spaced directions starting at positive x. The recording shows the state before each step and the choice about to be executed.",
    ]
    if model.spec.modular:
        props += ["Recall", "Level 1", "Level 2"]
        guide.append(
            "Recall is attention-weighted evidence of benefit minus injury. Levels 1 and 2 are the first two regulatory concentrations at the decision. Only the hybrid has auxiliary benefit and injury targets on the associated secretions."
        )
    if kinetic:
        props += ["Fast estimate", "Surface speed"]
        guide += [
            "Fast estimate is the attention-weighted prediction of benefit minus injury from this body's private weights. Surface speed is the incoming object's actual speed. It is zero while no surface is present."
        ]
    cue = "a different material" if stimulus.novel else "the same material"
    note = f"At tick 14, {cue} approaches on a collision course. "
    if arm == "no_recall":
        note += "Episode retrieval is blocked for the entire life. "
    if detail:
        note += detail + " "
    note += f"One CPU trajectory per branch, inspection seed {seed}. The diamond color is a display convention."
    pair = comparison(
        name,
        ("First contact helped", history[0]),
        ("First contact hurt", history[1]),
        extent=(extent, extent),
        periodic=False,
        metrics=("Balance", "Approach", "Visible rays"),
        properties=props,
        note=note,
    )
    pair["guide"] = guide
    pair["restProperty"] = 0
    pair["landmarks"] = [
        [0, "Start"],
        [6, "First outcome"],
        [14, "New approach"],
        [20, "Response"],
    ]
    return pair


def catalog(root, out, seed=610259, *, fits=SEEDS, scenes=SCENES):
    items = []
    for scene in scenes:
        for fit in fits:
            entry = record(root, fit, scene, seed=seed)
            file = f"encounter-{scene}-{fit}.json"
            save(out / file, entry)
            items.append(
                {"title": entry["name"], "file": file, "group": "Individual learning"}
            )
    update_catalog(out, items, "encounter-")


def update_catalog(out, items, prefix):
    existing = out / "catalog.json"
    others = json.loads(existing.read_text()) if existing.exists() else []
    others = [r for r in others if not r["file"].startswith(prefix)]
    existing.write_text(json.dumps(others + items, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--scene", choices=tuple(SCENES), default="contact")
    p.add_argument("--fit", type=int, default=SEEDS[0])
    p.add_argument("--catalog", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/contacts"))
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.catalog:
        catalog(args.root, args.out)
    else:
        save(
            args.out / f"encounter-{args.scene}-{args.fit}.json",
            record(args.root, args.fit, args.scene),
        )
