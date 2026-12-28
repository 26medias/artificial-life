"""Inspect a single new life with a selected or neutrally inherited marking."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from alife.analysis.recording import Frame, comparison, receptor_ring, rounded, save
from alife.core import RandomStream
from alife.experiments.archive import load
from alife.experiments.navigation import SEEDS
from alife.experiments.resemblance import schedule
from alife.experiments.select_resemblance import DEFAULT, ROOT, observer
from alife.learning.encounters import Course
from alife.spatial import normalize
from examples.record_contact import update_catalog

INSPECTION = 139073
SOURCE = Path("results/resemblance")
EXAMPLES = {"frequent": "Frequent contact", "rare": "Rare contact"}


def rings(obs, signals):
    image = obs["spectrum"][0]
    recall = signals["recall"][0]
    present = obs["present"][0]
    value = (recall[..., 0] - recall[..., 1]) * present
    return (
        receptor_ring("Recall by bearing", value, limits=(-1, 1)),
        receptor_ring("Attention", signals["attention"][0], limits=(0, 1)),
        receptor_ring("Proximity", obs["proximity"][0], limits=(0, 1)),
        *[
            receptor_ring(f"Surface {i + 1}", image[..., i], limits=(-1, 1))
            for i in range(6)
        ],
    )


def direction(x):
    return math.atan2(float(x[1]), float(x[0]))


def life(model, cfg, reference, mark, seed):
    data, draws = schedule(
        cfg, RandomStream(seed, "cpu", "appearance-demo"), reference, mark
    )
    course = Course(cfg, "cpu")
    fields, body = course.initial(data)
    memory = model.initial(data.layout, {})
    origin = body["position"][0, 0]
    gains = injuries = 0
    frames = []

    def xy(x):
        return cfg.box.move(x[0, 0] - origin, torch.full_like(origin, 0.5 * cfg.side))[
            0
        ]

    for t in range(cfg.steps):
        position = xy(body["position"])
        point = xy(fields["surfaces.position"])
        bearing = normalize(cfg.box.displacement(point - position))
        obs = course.eye.observe(fields, body)
        step = model.step(obs, memory, {}, draw=draws[t])
        memory = step.memory
        sig = step.signals
        command = sig["logits"][0, 0].softmax(-1) @ course.body.directions
        active = bool(fields["surfaces.active"][0, 0])
        projection = (command * bearing).sum() if active else 0
        similarity = (
            (reference[0] * fields["contact_spectrum"][0, 0]).sum() if active else 0
        )

        def readout(x, sig=sig, obs=obs):
            signed = x[..., 0] - x[..., 1]
            return (signed * sig["attention"] * obs["present"]).sum()

        metrics = [gains, injuries, similarity, projection]
        v = body["velocity"][0, 0]
        props = [
            v.norm(),
            step.actions["motor"][0, 0],
            obs["present"].sum(),
            readout(sig["recall"]),
            readout(sig["estimate"]),
            *sig["levels"][0, 0, :2],
        ]
        actor = [0, *map(rounded, [*position, cfg.radius, direction(v), *props])]
        markers = []
        if active:
            angle = direction(fields["surfaces.velocity"][0, 0])
            markers = [list(map(rounded, [*point, cfg.disc, angle]))]
        frames.append(
            Frame(
                t, list(map(rounded, metrics)), [actor], markers, rings=rings(obs, sig)
            )
        )
        fields, body, event = course.advance(fields, body, step.actions, t)
        gains += int(event["touch"][0, 0, 0])
        injuries += int(event["touch"][0, 0, 1])
    return frames, injuries


@torch.inference_mode()
def record(kind, *, fit=SEEDS[0], root=ROOT, source=SOURCE, member=0, seed=INSPECTION):
    if kind not in EXAMPLES or not 0 <= member < DEFAULT.members:
        raise ValueError("Unknown example")
    model, digest = observer(root, fit, "cpu")
    summary = load(source / "evaluation/summary.json")
    fit_row = summary["records"][summary["seeds"].index(fit)]
    rates = fit_row["tests"]["original"]["stable"]["hit"]
    frequent = kind == "frequent"
    pop = next(i for i, r in enumerate(rates) if (r > 0.5) == frequent)
    histories = []
    injuries = []
    contacts = 0
    for mode in ("stable", "neutral"):
        packet = load(source / "selection" / f"{mode}-{fit}.json.gz")
        if packet["settings"]["source"] != digest:
            raise ValueError("Navigation network changed")
        raw = packet["data"]
        if mode == "stable":
            contacts = sum(sum(r["hit"][pop]) for r in raw["events"])
        reference = torch.tensor(raw["reference"][pop])
        mark = torch.tensor(raw["descendants"]["visible"][pop][member])[None]
        frames, harm = life(model, DEFAULT.passage(), reference, mark, seed)
        histories.append(frames)
        injuries.append(harm)
    pair = comparison(
        "Inherited markings · " + EXAMPLES[kind],
        ("Selected for contact", histories[0]),
        ("Random parent sampling", histories[1]),
        extent=(DEFAULT.passage().side,) * 2,
        periodic=True,
        metrics=("Gains", "Injuries", "Similarity", "Approach"),
        properties=(
            "Speed",
            "Motor",
            "Visible rays",
            "Recall",
            "Fast estimate",
            "Level 1",
            "Level 2",
        ),
        note=(
            "At tick 28 a harmful surface appears. Only its inherited marking differs. Select Recall by bearing to inspect what the navigator remembered."
            if contacts
            else "The results are identical. There were no successful contacts during selection in this population, so both groups drew the same parents."
        ),
    )
    pair.update(
        focusBody=0,
        metricBody=0,
        restProperty=0,
        startTick=32,
        landmarks=[
            [0, "First surface"],
            [14, "Second surface"],
            [28, "Third surface"],
            [35, "Response"],
            [41, "Last decision"],
        ],
        guide=[
            "The diamond is a moving surface. Its display color is fixed. Select a Surface channel to inspect what this navigator actually sees on each of 32 bearings. The positions wrap around the edges.",
            "In the left population, individuals making contact had higher reproductive weight. On the right the probability of becoming a parent was equal. The navigator's shared training and the first two encounters are identical.",
            "Similarity compares the current marking to the earlier beneficial marking. It is a measurement for the reader. The brain sees noisy measurements and can feel the marking at contact. Approach is the expected motor direction projected toward the moving surface. Both values show zero in its absence.",
            "Gains and injuries count earlier contacts. Recall and fast estimate are the attention-weighted predictions of benefit minus harm from two private learning systems. Levels 1 and 2 are the first two internal concentrations.",
            f"Fit {fit}. The first population in the {EXAMPLES[kind].lower()} group was population {pop} (zero based), with {rates[pop]:.1%} contact in the earlier test. This is a separate CPU life, member {member} in generation 128, seed {seed}. Final injury count on the left was {injuries[0]} and on the right {injuries[1]}.",
        ],
    )
    return pair


def catalog(out):
    items = []
    for kind in EXAMPLES:
        pair = record(kind)
        file = f"resemblance-{kind}.json"
        save(out / file, pair)
        print(file, pair["guide"][-1], flush=True)
        items.append(
            {"file": file, "title": pair["name"], "group": "Inherited markings"}
        )
    update_catalog(out, items, "resemblance-")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/recordings"))
    torch.set_num_threads(2)
    catalog(p.parse_args().out)
