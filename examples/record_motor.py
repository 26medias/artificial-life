"""Record a private motor learner, its surroundings and its exact local inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.recording import comparison, observe, save, scalar_field
from alife.experiments import consolidation
from alife.experiments import motor_learning as physical
from alife.experiments.motor_learning import GROUP
from alife.neural.reinforcement import TraceRates
from examples.record_contact import update_catalog

INSPECTION_SEED = 115097
REVERSAL = 320
HORIZON = 640
TYPES = {
    "reversal": ("One motor changes direction", "Unchanged motor", "Reversed motor"),
    "retention": (
        "Forgetting after a motor change",
        "Full retention",
        "1% decay per step",
    ),
    "regulated": (
        "Private learning with a neural regulator",
        "Unchanged motor",
        "Reversed motor",
    ),
}
FIELDS = ("Recent net × 1,000", "Reserve", "Kept (%)", "Actor norm")


@torch.inference_mode()
def capture(cfg, kind, right, seed, root, ticks):
    retention = 0.99 if kind == "retention" and right else 1.0
    sim = physical.build(cfg, TraceRates(retention=retention))
    if kind == "regulated":
        fit = consolidation.SEEDS[0]
        brain, _ = consolidation.read(
            root / f"leaky-{fit}.json.gz", expected=("leaky", fit, consolidation.Fit())
        )
        sim.groups[GROUP].controller = brain
    state = sim.start(1, seed=seed)
    frames = []
    previous = []
    for t in range(ticks):
        if t == REVERSAL and (right or kind == "retention"):
            angle = state.groups[GROUP].body["mount"]
            state = physical.transplant(state, mount=(angle + 4) % 8)
        pop = state.groups[GROUP]
        body = pop.body
        step = sim(state)
        rec = step.records[GROUP]
        change = rec.events["food"] - rec.events["spent"]
        gate = rec.signals.get("retention")
        kept = retention if gate is None else float(gate[0, 0])
        current = step.state.groups[GROUP].memory
        metrics = [
            1000 * sum(previous[-32:]) / max(1, min(len(previous), 32)),
            body["energy"][0, 0],
            kept * 100,
            current["actor"][0, 0].norm(),
        ]
        properties = [
            body["velocity"].norm(dim=-1),
            body["mount"] * 45,
            rec.actions["motor"],
            rec.signals["error"],
        ]
        if kind == "regulated":
            metrics[0], metrics[2] = metrics[2], metrics[0]
            properties.extend(rec.signals["pool"].unbind(-1))
        layer = scalar_field(
            "Available stock",
            state.fields["stock"][0, :, :, 0],
            limits=(0, cfg.stock),
            samples=rec.observations["local"][0, :, :, 0],
            span=cfg.span,
        )
        frames.append(
            observe(state, GROUP, 0, metrics, properties=properties, layer=layer)
        )
        previous.append(float(change[0, 0]))
        state = step.state
    return frames


def record(
    kind,
    *,
    seed=INSPECTION_SEED,
    root=Path("results/consolidation/policies"),
    ticks=HORIZON,
):
    cfg = physical.Habitat()
    name, left, right = TYPES[kind]
    labels = ["Speed", "Mount (°)", "Command", "Error"]
    note = (
        "At tick 320 the right motor turns 180°. Both brains have learned from identical experiences until then."
        if kind != "retention"
        else "At tick 320 both motors turn 180°. The two learners have different rates of forgetting from birth."
    )
    guide = [
        "The map shows stock at the start of the tick. The body can sense only its center and eight tips, plus its reserve. Switch to Receptors to see the actual readings at that instant. The map is quantized for display. Readings come directly from the simulator.",
        "A white triangle points along the last movement. A circle indicates rest. Opposite edges connect. The hidden mounting angle is shown to observers. It rotates commands 1 through 8 clockwise from the right in 45° steps. Command 0 is rest.",
        "Reserve precedes movement. Recent net averages energy gained minus costs over up to 32 completed steps, scaled by 1,000. Error, retention and actor norm describe the update for the upcoming decision. The first decision has no preceding action to learn from.",
        f"Inspection seed {seed} is independent of the reported worlds. All private action and value weights start at zero. This pair illustrates two trajectories and does not estimate an average.",
    ]
    if kind == "regulated":
        labels.extend(("Pool 1", "Pool 2"))
        guide.append(
            f"Both panels use the first leaky regulator fit, {consolidation.SEEDS[0]}. Neural secretion and decay change two private concentrations. Their only influence on the motor is how much of the learned policy and value estimate carries forward."
        )
    item = comparison(
        name,
        (left, capture(cfg, kind, False, seed, root, ticks)),
        (right, capture(cfg, kind, True, seed, root, ticks)),
        extent=(cfg.side, cfg.side),
        periodic=True,
        metrics=(FIELDS[2], FIELDS[1], FIELDS[0], FIELDS[3])
        if kind == "regulated"
        else FIELDS,
        properties=labels,
        note=note,
    )
    events = [
        (0, "Birth"),
        (319, "Before"),
        (320, "Motor turns"),
        (321, "First feedback"),
        (352, "32 steps later"),
        (480, "Later"),
        (639, "Last decision"),
    ]
    if kind == "regulated":
        events.insert(4, (332, "12 steps later"))
    item.update(
        guide=guide,
        restProperty=0,
        focusBody=0,
        startTick=min(REVERSAL + (12 if kind == "regulated" else 32), ticks - 1),
        landmarks=[[t, s] for t, s in events if t < ticks],
    )
    return item


def catalog(out, root, regulated):
    items = []
    for kind in TYPES:
        if kind == "regulated" and not regulated:
            continue
        pair = record(kind, root=root)
        name = f"motor-{kind}.json"
        save(out / name, pair)
        items.append({"title": pair["name"], "group": "Motor learning", "file": name})
    update_catalog(out, items, "motor-")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/recordings"))
    p.add_argument("--root", type=Path, default=Path("results/consolidation/policies"))
    p.add_argument("--regulated", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    catalog(args.out, args.root, args.regulated)
