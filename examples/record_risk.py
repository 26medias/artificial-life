"""Replay the same remembered injury with different current reserves."""

import argparse
import math
from pathlib import Path

import torch

from alife.analysis import returning
from alife.analysis.recording import Frame, comparison, receptor_ring, rounded, save
from alife.core import Layout
from alife.experiments import risk
from alife.experiments.evaluate_risk import POLICIES
from alife.habitats.encounters import FieldOfView
from alife.learning.risk import Course
from examples.record_contact import update_catalog

SEED = 198301
FIT = 197011


def select(course, brain, layout):
    """Pick the first pair that both survive and whose frail twin needs recall."""
    state, draws = returning.condition(course, brain, layout, SEED, 0)

    def survives(need, arm="intact"):
        _, end, _ = returning.return_trial(course, brain, state, draws, need, arm)
        return end.alive

    candidates = (
        survives("hungry") & survives("frail") & ~survives("frail", "no_recall")
    )
    if not candidates.any():
        raise ValueError("No matching pair in the replay batch")
    return int(candidates.nonzero()[0, 0])


def frame(course, state, decision, event, origin, i):
    cfg = course.cfg
    body, fields = state.body, state.fields
    signals = decision.signals
    obs = course.eye.observe(fields, body)
    view = FieldOfView(cfg).observe(fields, body)
    rings = (
        receptor_ring("Recalled injury", signals["recall"][i, ..., 1], limits=(0, 1)),
        receptor_ring("Motor attention", signals["attention"][i], limits=(0, 1)),
        receptor_ring("Gland attention", signals["gland_attention"][i], limits=(0, 1)),
        *(
            receptor_ring(f"Band {k + 1}", x, limits=(-1, 1))
            for k, x in enumerate(obs["spectrum"][i].unbind(-1))
        ),
        receptor_ring("Observer distance cue", view["proximity"][i], limits=(0, 1)),
        receptor_ring("Observer visibility", view["present"][i], limits=(0, 1)),
    )

    def point(x):
        return cfg.box.displacement(x[i, 0] - origin) + 1.4

    def heading(v):
        return math.atan2(v[1], v[0])

    speed = body["velocity"][i, 0]
    properties = [
        *point(body["position"]),
        cfg.radius,
        heading(speed),
        speed.norm(),
        decision.actions["motor"][i, 0],
        cfg.reach,
        *signals["levels"][i, 0],
        *signals["drive"][i, 0],
        signals["log_prob"][i, 0].exp() if state.tick >= 8 else 1.0,
        *event["after"][i, 0],
    ]
    metrics = [*body["reserves"][i, 0], event["food"][i, 0], event["damage"][i, 0]]
    markers = []
    if fields["surfaces.active"][i, 0]:
        surface = [
            *point(fields["surfaces.position"]),
            cfg.disc,
            heading(fields["surfaces.velocity"][i, 0]),
        ]
        markers.append(list(map(rounded, surface)))
    return Frame(
        state.tick,
        list(map(rounded, metrics)),
        [[0, *map(rounded, properties)]],
        markers,
        rings=rings,
    )


@torch.inference_mode()
def recording(root=POLICIES):
    brain = risk.read(root, "buffered", FIT)
    layout = Layout(64, 1, torch.device("cpu"))
    cfg = returning.arena(risk.SCENE)
    course = Course(cfg, risk.LAW)
    i = select(course, brain, layout)
    data, draws = returning.scheduled(
        cfg, risk.LAW, layout, SEED, 0, injured=True, novel=False
    )
    state = course.begin(brain, data)
    origin = state.body["position"][i, 0]
    rest = layout.zeros(dtype=torch.long)
    frames = []
    for tick in range(8):
        moved, choice, event = course.step(brain, state, forced=rest)
        frames.append(frame(course, state, choice, event, origin, i))
        state = moved
        if tick == 0:
            stores = course.law.stores
            state = returning.with_stores(state, (stores.capacity, stores.strength))

    def branch(need):
        current = returning.with_stores(state, returning.NEEDS[need])
        path = list(frames)
        for draw in draws:
            moved, decision, events = course.step(brain, current, draw=draw)
            path.append(frame(course, current, decision, events, origin, i))
            current = moved
        if not current.alive[i, 0]:
            raise ValueError("Replay no longer reproduces both survivors")
        return path

    left = branch("hungry")
    right = branch("frail")
    actions = [t for t in range(8, 16) if left[t].bodies[0][6] != right[t].bodies[0][6]]
    hit = [t for t in range(8, 16) if left[t].metrics[-1] > 0]
    if len(hit) != 1 or not actions or not 8 < actions[0] < hit[0] < 15:
        raise ValueError("The selected decision sequence has changed")
    pair = comparison(
        "When a meal is worth the injury",
        ("Low energy", left),
        ("Low integrity", right),
        extent=(2.8, 2.8),
        periodic=False,
        metrics=("Energy", "Integrity", "Intake", "Damage"),
        properties=(
            "Speed",
            "Motor",
            "Reach",
            *(f"Level {k + 1}" for k in range(4)),
            *(f"Drive {k + 1}" for k in range(4)),
            "Choice chance",
            "Next energy",
            "Next integrity",
        ),
        note="One body remembers an injury. At tick 8 we make two copies with different reserves. Both see the same material approaching again.",
        optics={"relative": False, "reach": 2, "proximity": 9, "present": 10},
    )
    pair.update(
        startTick=actions[0],
        focusBody=0,
        restProperty=0,
        landmarks=[
            [0, "First injury"],
            [8, "Split reserves"],
            [actions[0], "Different moves"],
            [hit[0], "Second contact"],
            [15, "Both survive"],
        ],
        guide=[
            "The body must rest for eight ticks. A contact adds 14 energy and costs 18 integrity. We refill both reserves after the first contact and keep its memory. Seven empty images clear the visual history.",
            "At tick 8 the left body receives 8 energy and 28 integrity. The right receives 24 and 6. Each tick costs one energy and repairs one integrity. Missing this meal would starve the left body. Touching it would kill the right.",
            "Bands 1 to 6 are the optical readings at 64 bearings. The diamonds, distance cue and visibility show geometry available to the observer. The arrows show previous motion. Recalled injury estimates harm from the similarity of the viewed spectrum to the stored touch.",
            "Motor 0 means rest. Motor 1 moves right, followed by seven directions in 45° clockwise steps. Both copies use the same random draw each tick. Choice chance gives the probability of the selected motor command, set to one during forced rest.",
            f"At tick {actions[0]}, compare the identical image and injury recall with the different gland levels and motor commands. Intake and damage are consequences of that tick’s movement. Next energy and integrity precede any experimental refill.",
            f"Selected CPU illustration with fit {FIT} and seed {SEED}. Pair {i + 1} was the first of 64 where both copies survived but the vulnerable copy died if we blocked recall at the return. The replay sample is separate from the measured trials.",
        ],
    )
    return pair


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=POLICIES)
    parser.add_argument("--out", type=Path, default=Path("runs/risk-view"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    item = recording(args.root)
    save(args.out / "risk.json", item)
    update_catalog(
        args.out,
        [{"file": "risk.json", "title": item["name"], "group": "Individual learning"}],
        "risk.json",
    )
    print(item["guide"][-1])
