"""Follow both members of a pursuit from one shared injury, without a renderer."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.recording import Frame, comparison, rounded, save
from alife.experiments import evaluate_pursuer as study
from alife.experiments import pursuer as chase
from examples.record_contact import update_catalog

INSPECTION_SEED = 114163
SPEEDS = {"medium": 0.085, "fast": 0.125}
METRICS = ("Energy #0", "Separation", "Recall #0", "Pump wait #1")
PROPERTIES = ("Speed", "Energy", "Visible rays", "Approach", "Feedback", "Wait")


def capture(state, step, cfg, report):
    focal = state.groups[chase.FOCAL]
    other = state.groups[chase.OTHER]
    delta = cfg.habitat().box.displacement(
        other.body["position"][0, 0] - focal.body["position"][0, 0]
    )
    distance = delta.norm()
    direction = delta / distance.clamp_min(1e-9)
    alive = bool(focal.alive[0, 0])
    signal = step.records[chase.FOCAL].signals
    attention = signal["attention"][0, 0]
    recall = signal["recall"][0, 0]
    evidence = ((recall[:, 0] - recall[:, 1]) * attention).sum()
    data = [
        focal.body["energy"][0, 0],
        distance if alive else 0.0,
        evidence if alive else 0.0,
        other.body["recovery"][0, 0],
    ]
    bodies = []
    # Slot IDs are local to each group. With no births and one body per group,
    # the group index is a stable recording ID.
    for uid, group in enumerate((chase.FOCAL, chase.OTHER)):
        if not state.groups[group].alive[0, 0]:
            continue
        b = state.groups[group].body
        r = step.records[group]
        velocity = b["velocity"][0, 0]
        heading = torch.atan2(velocity[1], velocity[0])
        approach = r.intents["velocity"][0, 0] @ (direction if uid == 0 else -direction)
        feedback = b["feedback"][0, 0]
        value = feedback[0] - feedback[1]
        if uid == 0 and state.tick == chase.FIRST + 1 and report == "opposite":
            value = -value
        values = [
            *b["position"][0, 0],
            b["radius"][0, 0],
            heading,
            velocity.norm(),
            b["energy"][0, 0],
            r.observations["present"][0, 0].sum(),
            approach if alive else 0.0,
            value,
            b["recovery"][0, 0],
        ]
        bodies.append([uid, *map(rounded, values)])
    return Frame(state.tick, list(map(rounded, data)), bodies, [])


@torch.inference_mode()
def record(root, family, fit, speed, *, seed=INSPECTION_SEED):
    brain, senses = study.policy(root, family, fit)
    cfg = chase.Encounter(worlds=1, speed=SPEEDS[speed], turn=0.5, seed=seed)
    sim = chase.build(brain, senses, cfg)
    state = chase.start(sim, cfg)
    opening = []
    for tick in range(chase.FIRST + 1):
        chase.phase(sim, tick)
        step = sim(state)
        opening.append(capture(state, step, cfg, "accurate"))
        state = step.state
    if float(state.groups[chase.FOCAL].body["energy"][0, 0]) != 2.5:
        raise RuntimeError("Expected a single physical withdrawal")

    def branch(report):
        frames = list(opening)

        def observe(before, step):
            frames.append(capture(before, step, cfg, report))

        outcome = chase.follow(sim, cfg, state, report, observe=observe)
        if int(outcome["life"]) != sum(len(f.bodies) == 2 for f in frames[7:]):
            raise RuntimeError("Recorded presence disagrees with the survival test")
        return frames

    pair = comparison(
        f"Pursuit at {cfg.speed:g} · {family.title()} fit {fit}",
        ("Injury reported", branch("accurate")),
        ("Gain reported", branch("opposite")),
        extent=(cfg.side, cfg.side),
        periodic=True,
        metrics=METRICS,
        properties=PROPERTIES,
        note=(
            "Body 0 loses the same unit of energy in both panels. Only its reading "
            "at tick 7 changes. Body 1 turns toward its optical image and can take "
            f"energy again at tick 19. Inspection seed {seed}."
        ),
    )
    pair.update(
        restProperty=0,
        focusBody=0,
        startTick=19,
        landmarks=[
            [0, "Start"],
            [6, "First contact"],
            [7, "Feedback"],
            [19, "Pump ready"],
            [36, "Pursuit"],
            [95, "Last decision"],
        ],
        guide=[
            "The selected body is white. The smaller body, 0, uses a trained neural controller. The larger one, 1, follows a programmed turning rule. Both bodies can cross each other and the edge of this periodic world.",
            "The body rests through the first contact. Feedback is the signed contact reading delivered to the controller. The simulated transfer is unchanged. All later readings are accurate.",
            "Frames show the state before movement. A circle is stationary. A pointed shape shows the previous heading. Speed refers to that movement. Approach projects the impending velocity toward the partner. A negative value indicates withdrawal.",
            "Recall is evidence of benefit minus injury from the private memory, averaged with the controller's visual attention. Pump wait counts full ticks before another withdrawal can start. Contact can occur anywhere along a step.",
            "After body 0 dies its track ends. The other body keeps moving. Separation, approach and recall display zero when the pair no longer exists. Each recording uses one fixed world distinct from the study worlds.",
        ],
    )
    return pair


def catalog(root, out):
    items = []
    for speed in SPEEDS:
        for family, fits in study.FAMILIES.items():
            for fit in fits:
                item = record(root, family, fit, speed)
                name = f"pursuit-{speed}-{fit}.json"
                save(out / name, item)
                items.append(
                    {"title": item["name"], "file": name, "group": "Reactive pursuit"}
                )
    update_catalog(out, items, "pursuit-")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("runs/recordings"))
    args = p.parse_args()
    torch.set_num_threads(2)
    catalog(args.root, args.out)
