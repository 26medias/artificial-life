"""Follow a freely chosen interaction and its alternative futures."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.recording import (
    comparison,
    observe,
    receptor_ring,
    rounded,
    save,
    scalar_field,
)
from alife.core import RandomStream
from alife.experiments.exchange_learning import GROUP, Ecology, build, probe
from alife.experiments.first_exchange import Study, block, discover, first_feedback
from examples.record_contact import update_catalog

HORIZON = 1024
INSPECTION = Study(worlds=16, batches=1, first_seed=129101)
PAIRS = {
    "success": ("One early success", True, False),
    "sensing": ("Hiding one success", True, True),
    "loss": ("One early loss", False, False),
}


def frame(state, world, obs, actions, reading):
    cfg = Ecology()
    pop = state.groups[GROUP]
    body = pop.body
    sensed = torch.where(
        pop.memory["experienced"], reading - pop.memory["previous"], 0.0
    )
    metrics = [0.0, 0.0, 1000 * sensed[world, 0], body["energy"][world, 0]]
    properties = [
        body["velocity"].norm(dim=-1),
        actions["pump"],
        actions["motor"],
        body["energy"],
        1000 * sensed,
    ]
    layer = scalar_field(
        "Available stock",
        state.fields["stock"][world, :, :, 0],
        limits=(0, cfg.stock),
        samples=obs["local"][world, :, :, 0],
        span=cfg.span,
    )
    top = 2 * cfg.speed
    rings = (
        receptor_ring(
            "Scent", obs["odor"][world, :, :, 0], limits=(0, 0.10), center=True
        ),
        receptor_ring("Visible surface", obs["present"][world], limits=(0, 1)),
        receptor_ring("Proximity", obs["proximity"][world], limits=(0, 1)),
        receptor_ring(
            "Relative motion X", obs["motion"][world, :, :, 0], limits=(-top, top)
        ),
        receptor_ring(
            "Relative motion Y", obs["motion"][world, :, :, 1], limits=(-top, top)
        ),
        receptor_ring("Touch", obs["touch"][world], limits=(0, 1)),
    )
    return observe(
        state, GROUP, world, metrics, properties=properties, layer=layer, rings=rings
    )


def capture(sim, pair, world, initial, report, steps):
    obs = sim.groups[GROUP].sensor(
        pair.before, GROUP, RandomStream(0, pair.before.device)
    )
    frames = [
        frame(pair.before, world, obs, pair.measurements["actions"], obs["energy"])
    ]
    actors = [initial.groups[GROUP].memory["actor"][world, :1]]
    state = initial
    for t in range(1, steps + 1):
        step = first_feedback(sim, state, report) if t == 1 else sim(state)
        rec = step.records[GROUP]
        reading = rec.observations["energy"].clone()
        if t == 1:
            reading[world, 0] = report.groups[GROUP].body["energy"][world, 0]
        frames.append(frame(state, world, rec.observations, rec.actions, reading))
        state = step.state
        actors.append(state.groups[GROUP].memory["actor"][world, :1])
    # These readouts never enter the run. They use the same private weights
    # that produced each frame's upcoming choice, after processing feedback.
    test = probe("intact", torch.stack(actors))[:, 0]
    for row, scene in zip(frames, test, strict=True):
        row.metrics[:2] = [rounded(100 * scene[0, 0]), rounded(scene[1, 2])]
    return frames


@torch.inference_mode()
def record(kind, *, cfg=INSPECTION, steps=HORIZON):
    name, took, hidden = PAIRS[kind]
    if not 1 <= steps <= cfg.times()[-1]:
        raise ValueError("Select a horizon within the study")
    sim = build(slots=cfg.slots)
    pair = discover(sim, cfg, 0)
    eligible = (pair.measurements["took"] == took).nonzero().flatten()
    if not len(eligible):
        raise ValueError("No matching interaction in these worlds")
    w = int(eligible[0])
    jam = block(sim, pair)
    partner = int(pair.measurements["partner"][w].long().argmax())
    active, idle = (0, partner) if took else (partner, 0)
    event = int(pair.ticks[w])
    left = capture(sim, pair, w, pair.after, pair.after, steps)
    right = capture(sim, pair, w, pair.after if hidden else jam, jam, steps)
    setup = (
        "Energy flows on both sides. On the right, body 0 senses the reserve change it would have felt if the pump had failed."
        if hidden
        else "The pump jams once on the right. The pump costs the same effort on both sides."
    )
    item = comparison(
        name,
        ("Energy flows", left),
        ("Success hidden" if hidden else "Pump blocked once", right),
        extent=(Ecology().side,) * 2,
        periodic=True,
        metrics=["Take (%)", "Approach", "Sensed × 1,000", "Reserve"],
        properties=["Speed", "Pump", "Motor", "Energy", "Sensed × 1,000"],
        note=f"At tick 0, body {active} tries to take energy from body {idle}. {setup} Tick 1 shows the first feedback.",
    )
    guide = [
        "The plots always follow body 0. Take (%) measures the probability of trying to take energy in a fixed test scene. Approach measures movement toward a surface just outside contact. Each test averages eight bearings. The tests leave the actual world unchanged.",
        "Sensed is the change in reserve reaching the learner, scaled by 1,000. Reserve is the true energy before movement. Only one reading can be changed, at tick 1. After that the body learns from actual changes again.",
        "Select a body for its surroundings and next commands. Pump 1 tries to take energy, −1 offers energy and 0 is idle. Motor 0 is rest. Motors 1 through 8 go clockwise from the right. A triangle shows the last motion, a circle shows rest and opposite edges meet.",
        "Full field shows all stock. Receptors show what the selected body samples before moving. Stock and scent include a center reading. The other channels show the first surface along each ray within one world unit. Proximity increases from zero to one as the surface gets closer. Motion is relative to the observer. X points right and Y points down. Touch measures a surface inside the body radius before movement. A transfer can occur during movement.",
        f"This is the first qualifying life for this role in an independent CPU batch with seed {cfg.first_seed}. World {int(pair.worlds[w])}, original tick {event}. The following {steps} updates start with a fresh paired stream. One pair illustrates possible outcomes. The published estimates use separate worlds.",
    ]
    points = [
        (0, "Interaction"),
        (1, "First feedback"),
        (2, "Next step"),
        (64, "64 updates"),
        (256, "256"),
        (512, "512"),
        (1024, "1,024"),
    ]
    first = next(
        (
            a.tick
            for a, b in zip(left, right, strict=True)
            if any(u[6:8] != v[6:8] for u, v in zip(a.bodies, b.bodies, strict=True))
        ),
        None,
    )
    if first is not None:
        points = sorted(
            [(t, s) for t, s in points if t != first]
            + [
                (
                    first,
                    "First different choice"
                    if first != 1
                    else "Feedback and first difference",
                )
            ]
        )
        guide.append(
            f"The first different motor or pump command in the group occurred at tick {first}. Positions reflect the previous command, so a difference in movement appears one tick later."
        )
    item.update(
        guide=guide,
        restProperty=0,
        focusBody=0,
        metricBody=0,
        startTick=1,
        landmarks=[[t, s] for t, s in points if t <= steps],
    )
    return item


def catalog(out):
    items = []
    for kind in PAIRS:
        pair = record(kind)
        file = f"exchange-{kind}.json"
        save(out / file, pair)
        print(file, pair["guide"][-1], flush=True)
        items.append(
            {"title": pair["name"], "group": "Individual experience", "file": file}
        )
    update_catalog(out, items, "exchange-")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/recordings"))
    torch.set_num_threads(2)
    catalog(parser.parse_args().out)
