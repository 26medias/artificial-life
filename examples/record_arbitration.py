"""Branch the same life at dusk by exchanging the gate's four concentrations."""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.recording import Frame, comparison, rounded, save
from alife.core import RandomStream
from alife.experiments import arbitration as a
from alife.experiments import arbitration_memory as m
from examples.record_contact import update_catalog
from examples.record_nocturnal import chemical_scene, scent_layer

GATES = Path("results/arbitration/gates")
MOTOR = a.SEEDS[0]
N = 256
COMMUNITIES = 48
RECIPIENT = 176001
DONOR = 176002
CHOICES = {"injury": (171, 54, -1), "gain": (9, 55, 1)}
PROPERTIES = (
    "Speed",
    "Motor",
    "Last outcome",
    "Linked move",
    "Plain move",
    "Disagreement",
    *(f"Before {i + 1}" for i in range(4)),
    *(f"After {i + 1}" for i in range(4)),
)


def frame(state, record, j, sensor, resolution, offset):
    pop = state.groups[a.SINGLE]
    body = pop.body
    speed = body["velocity"][j, 0]
    angle = math.atan2(speed[1], speed[0])
    signals = record.signals
    weight = signals["weight"][j, 0]
    move = 1 - signals["logits"][j, 0].softmax(-1)[0]
    effect = body["feedback"][j, 0, 0] - body["feedback"][j, 0, 1]
    metrics = [weight, move, effect, body["balance"][j, 0]]
    properties = [
        speed.norm(),
        record.actions["motor"][j, 0],
        effect,
        *signals["features"][j, 0, -3:],
        *pop.memory["g.pool"][j, 0],
        *signals["levels"][j, 0],
    ]
    position = (body["position"][j, 0] + offset) % a.SOLO.side
    row = [
        0,
        *map(rounded, [*position, body["radius"][j, 0], angle, *properties]),
    ]
    display = dict(state.fields)
    for key in ("surfaces.position", "pulse.position"):
        display[key] = (display[key] + offset) % a.SOLO.side
    markers, rings = chemical_scene(display, record.observations, speed, j)
    layer = scent_layer(display, a.SOLO.side, sensor.plume, j, resolution)
    return Frame(state.tick, list(map(rounded, metrics)), [row], markers, layer, rings)


def pair(case, traces, donor):
    index, t, effect = CHOICES[case]
    x, y = traces
    for s in range(48):
        if x[s] != y[s]:
            raise ValueError("A branch changed its earlier life")
    for s in (48, 49):
        left, right = x[s], y[s]
        if (
            left.rings != right.rings
            or left.bodies[0][:6] != right.bodies[0][:6]
            or left.bodies[0][7:11] != right.bodies[0][7:11]
            or left.metrics[2:] != right.metrics[2:]
        ):
            raise ValueError("Different histories before the first altered choice")
    if (
        x[48].bodies[0][6] != 0
        or y[48].bodies[0][6] != 0
        or x[49].bodies[0][6] != 4
        or y[49].bodies[0][6] != 0
        or x[t].metrics[2] != 0
        or y[t].metrics[2] != effect
    ):
        raise ValueError("Selected action or feedback changed")
    avoid = case == "injury"
    u = RandomStream(
        RECIPIENT, "cpu", "step", "49", "populations", a.SINGLE, "controller"
    )
    threshold = 1 - float(u.uniform(N, 1)[index, 0])
    if not y[49].metrics[1] < threshold < x[49].metrics[1]:
        raise ValueError("Motion probabilities must bracket the common draw")
    result = comparison(
        "A movement that prevented injury"
        if avoid
        else "A movement that missed a gain",
        ("Original concentrations", x),
        ("Concentrations from a crowd", y),
        extent=(a.SOLO.side,) * 2,
        periodic=True,
        metrics=("Link weight", "Move chance", "Last outcome", "Net so far"),
        properties=PROPERTIES,
        note="At dusk only the right body's four gate concentrations change. Both keep their own map, memories and surroundings.",
    )

    def percent(v):
        return f"{100 * v:.1f}%"

    result.update(
        startTick=49,
        focusBody=0,
        restProperty=0,
        landmarks=[
            [0, "Birth"],
            [47, "Last light"],
            [48, "Exchange"],
            [49, "Move or rest"],
            [t, "Contact feedback"],
            [60, "Next release"],
        ],
        guide=[
            "One life branches just before tick 48, when sight switches off. The right copy receives four concentrations from the gate of an equally old body in a crowded habitat. The experimenter makes this change once. Both copies use identical random draws.",
            "At tick 49 the receptors and the two proposals still agree across copies. "
            f"The gate gives the linked proposal {percent(x[49].metrics[0])} of the weight on the left and {percent(y[49].metrics[0])} on the right. "
            f"The chance of moving is {percent(x[49].metrics[1])} and {percent(y[49].metrics[1])}. A move occurs when this exceeds the shared random threshold of {percent(threshold)}. Motor 4 moves the left body. Motor 0 rests.",
            f"At tick {t} the right copy reports "
            + (
                "an injury. The left avoided it."
                if avoid
                else "a gain. The left missed it."
            )
            + " In a separate test we set just the command at tick 49, then allowed free action. With either set of concentrations, command 0 led to this contact and command 4 avoided it.",
            "The arrows show previous motion. The motor number gives the next action. Linked move and Plain move are the probabilities proposed with and without the acquired sensory link. Before and After give concentrations on either side of the current update.",
            "The periodic map is centered on the dusk encounter. Diamonds mark drifting surfaces. The map shows log(1 + 4 × total concentration). The body samples eight sites for each of nine compounds. Light 1–6 show the measured image until tick 48 and zeros while closed.",
            f"Illustration selected for the same change of action and a different contact from 256 CPU lives. Motor {MOTOR}, recipient seed {RECIPIENT}, world {index}. Donor seed {DONOR}, world {donor[0]}, slot {donor[1]}. This pair does not estimate the average effect.",
        ],
    )
    return result


def force_one_move(sim, state):
    """Cross the single action with each gate state, then restore free decisions."""
    before = sim(state).state
    controller = sim.groups[a.SINGLE].controller
    for command in (0, 4):

        def override(module, args, decision, command=command):
            actions = decision.actions["motor"].clone()
            for j, _, _ in CHOICES.values():
                actions[j] = command
            return replace(decision, actions={"motor": actions})

        hook = controller.register_forward_hook(override)
        try:
            current = sim(before).state
        finally:
            hook.remove()
        while current.tick <= 55:
            feedback = current.groups[a.SINGLE].body["feedback"]
            for j, t, effect in CHOICES.values():
                expected = effect if current.tick == t and command == 0 else 0
                good, harm = feedback[j, 0].tolist()
                if good != max(0, expected) or harm != max(0, -expected):
                    raise ValueError("Contact after the single command changed")
            current = sim(current).state


@torch.inference_mode()
def recordings(root=GATES, *, resolution=48):
    brain = a.read(root, MOTOR, "pool")
    sim = a.sparse(brain)
    sensor = sim.groups[a.SINGLE].sensor
    shared = a.crowded(brain)
    crowd, _ = m.e.daylight(shared, a.d.GROUP, COMMUNITIES, DONOR)
    state = sim.start(N, seed=RECIPIENT)
    clips = {k: [[], []] for k in CHOICES}
    daylight = []
    for _ in range(a.d.LIGHT.day):
        step = sim(state)
        daylight.append((state, step.records[a.SINGLE]))
        state = step.state
    original = state.groups[a.SINGLE]
    # One rigid translation in whole display cells for both complete histories.
    cell = a.SOLO.side / resolution
    offsets = (
        (a.SOLO.side / 2 - original.body["position"][:, 0]) / cell
    ).round() * cell
    for before, record in daylight:
        for k, (j, _, _) in CHOICES.items():
            f = frame(before, record, j, sensor, resolution, offsets[j])
            for panel in clips[k]:
                panel.append(f)
    banks, _, ids = m.donors(original, crowd.groups[a.d.GROUP], N)
    changed = m.transfer(state, {**m.private(original), "pool": banks["-+"]["pool"]})
    m.e.compare(state, changed, a.SINGLE)
    for branch, source in enumerate((state, changed)):
        force_one_move(sim, source)
        for _ in range(a.d.LIGHT.night):
            step = sim(source)
            for k, (j, _, _) in CHOICES.items():
                clips[k][branch].append(
                    frame(
                        source,
                        step.records[a.SINGLE],
                        j,
                        sensor,
                        resolution,
                        offsets[j],
                    )
                )
            source = step.state
    return {k: pair(k, clip, ids[CHOICES[k][0]]) for k, clip in clips.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=GATES)
    p.add_argument("--out", type=Path, default=Path("runs/arbitration-view"))
    args = p.parse_args()
    torch.set_num_threads(2)
    catalog = []
    for name, item in recordings(args.root).items():
        filename = f"arbitration-{name}.json"
        save(args.out / filename, item)
        catalog.append(
            {"file": filename, "title": item["name"], "group": "Individual learning"}
        )
    update_catalog(args.out, catalog, "arbitration-")
