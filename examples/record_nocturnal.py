"""Follow one lingering odor through the first choices in darkness."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from alife.analysis.recording import (
    Frame,
    comparison,
    receptor_ring,
    rounded,
    save,
    scalar_field,
)
from alife.core import Layout
from alife.experiments import evaluate_nocturnal as ev
from alife.experiments import nocturnal as n
from alife.habitats.trails import material_emission
from alife.learning.encounters import batch
from alife.learning.vapor import TrailCourse
from examples.record_contact import update_catalog

ROOT = Path("results/nocturnal/policies")
SEED = 167173
COUNT = 256
INDEX = 4
SIZE = 64


def plane(fields, course, j, resolution):
    return scent_layer(fields, course.cfg.side, course.eye.plume, j, resolution)


def scent_layer(fields, size, plume, j, resolution):
    """Measure after the decision for the observer. Sum before mapping to a color."""
    x = (0.5 + torch.arange(resolution)) * (size / resolution)
    points = torch.stack(torch.meshgrid(x, x, indexing="ij"), -1)
    amount = fields["pulse.amount"][j].sum(-1, keepdim=True)
    density = plume.sample(fields["pulse.position"][j], amount, points.flatten(0, 1))
    return scalar_field(
        "Log total scent",
        torch.log1p(4 * density).view(resolution, resolution),
        limits=(0, 3),
    )


def chemical_scene(fields, obs, speed, j):
    markers = []
    for i in fields["surfaces.active"][j].nonzero().flatten():
        v = fields["surfaces.velocity"][j, i]
        markers.append(
            list(
                map(
                    rounded,
                    [
                        *fields["surfaces.position"][j, i],
                        fields["surfaces.radius"][j, i],
                        math.atan2(v[1], v[0]),
                    ],
                )
            )
        )
    rings = []
    for key, title, sites, bands, limits in (
        ("odor", "Compound", 8, 9, (0, 2.5)),
        ("light", "Light", 64, 6, (-1, 1)),
    ):
        # Inactive arrays are explicitly labeled as closed in the guide.
        values = obs[key][j] if key in obs else speed.new_zeros(1, sites, bands)
        for band in range(bands):
            rings.append(
                receptor_ring(f"{title} {band + 1}", values[..., band], limits=limits)
            )
    return markers, tuple(rings)


def frame(t, j, fields, body, obs, decision, layer):
    speed = body["velocity"][j, 0]
    angle = math.atan2(speed[1], speed[0])
    brain = decision.signals
    recall = brain["recall"][j, 0]
    movement = 1 - brain["logits"][j, 0].softmax(-1)[0]
    outcome = body["feedback"][j, 0, 0] - body["feedback"][j, 0, 1]
    properties = [
        speed.norm(),
        decision.actions["motor"][j, 0],
        int("odor" in obs),
        outcome,
        decision.memory["occupied"][j, 0].sum(),
        *brain["levels"][j, 0],
        *brain["secretion"][j, 0],
    ]
    record = [
        0,
        *map(
            rounded, [*body["position"][j, 0], body["radius"][j, 0], angle, *properties]
        ),
    ]
    markers, rings = chemical_scene(fields, obs, speed, j)
    metrics = [recall[0], recall[1], movement, body["balance"][j, 0]]
    return Frame(t, list(map(rounded, metrics)), [record], markers, layer, tuple(rings))


def trail_share(fields, texture, cfg, j, course, body):
    # Attribute the physical mixture after the action, before the
    # receptors' nonlinear response. Old releases can have multiple origins.
    active = fields["surfaces.active"][j]
    if active.sum() != 1 or not active[-1]:
        raise ValueError("Expected a single newly released surface at the switch")
    torch.testing.assert_close(fields["contact_spectrum"][j, -1], texture)
    amount = fields["pulse.amount"][j]
    pulse = material_emission(texture, cfg.compounds, cfg.contrast)
    same = (amount - pulse).abs().amax(-1) < 1e-6
    if same[:4].any() or not same[4:].any():
        raise ValueError("Expected the matching trail to be at least five ticks old")
    position = fields["pulse.position"][j]
    sites = body["position"][j, 0] + body["radius"][j, 0] * course.eye.directions
    split = torch.stack([same, ~same], -1) * amount.sum(-1, keepdim=True)
    contributions = course.eye.plume.sample(position, split, sites).sum(0)
    share = float(contributions[0] / contributions.sum())
    if not 0.9999 < share < 1:
        raise ValueError("Unexpected mixture in the selected demonstration")
    return share, same


def remove_trail(model, course, fields, body, state, draws, j, same):
    """Fork before tick 48. Remove old matching releases once, leaving future releases intact."""
    amount = fields["pulse.amount"].clone()
    amount[j][same] = 0
    fields = {**fields, "pulse.amount": amount}
    first_move = None
    for t in range(48, 55):
        obs = course.observe(fields, body, t)
        if obs["feedback"][j, 0].any():
            raise ValueError(
                "Expected no contact feedback through tick 54 after the cut"
            )
        decision = model.step(obs, state, {}, draw=draws[t])
        if t == 49:
            probability = 1 - float(decision.signals["logits"][j, 0].softmax(-1)[0])
        if first_move is None and decision.actions["motor"][j, 0]:
            first_move = t
        state = decision.memory
        fields, body, _ = course.advance(fields, body, decision.actions, t)
    if first_move is None or first_move <= 49:
        raise ValueError("Expected a later movement in the selected history")
    return probability, first_move


@torch.inference_mode()
def recordings(root=ROOT, *, resolution=SIZE):
    j = INDEX
    model = n.read(root, 167011)
    layout = Layout(COUNT, 1, torch.device("cpu"))
    data, draws = batch(n.TASK, layout, SEED, 0)
    axes = ev.coordinates(SEED, COUNT, model.codec.spec.keys, "cpu")
    items = {}
    # The same physical map can serve identical branches at this tick.
    fields_by_time = {}
    for world in ("dusk", "reversal"):
        test = ev.conditions()[world]
        course = TrailCourse(test.task, "cpu", exposure=test.exposure)
        panels = []
        for reflected, label in (
            (False, "Shared memory keys"),
            (True, "Reflected odor keys"),
        ):
            model.odor_axes = axes if reflected else torch.ones(model.codec.spec.keys)
            fields, body = course.initial(data)
            state = model.initial(layout, {})
            frames = []
            for t in range(61):
                obs = course.observe(fields, body, t)
                decision = model.step(obs, state, {}, draw=draws[t])
                if t == 44:
                    if obs["feedback"][j, 0, 1] != 1:
                        raise ValueError(
                            "Expected the injury on the last light encounter"
                        )
                    texture = body["last_touch"][j, 0].clone()
                if t == 48:
                    fraction, same = trail_share(
                        fields, texture, test.chemistry, j, course, body
                    )
                    if not reflected:
                        cut, first = remove_trail(
                            model, course, fields, body, state, draws, j, same
                        )
                if t == 49 and not reflected:
                    intact = 1 - float(decision.signals["logits"][j, 0].softmax(-1)[0])
                if t == 54:
                    expected = torch.zeros(2)
                    if reflected:
                        expected[int(world == "dusk")] = 1
                    torch.testing.assert_close(obs["feedback"][j, 0], expected)
                # Positions and amounts determine the display, independently
                # of the motor policy and of whether a surface will harm it.
                signature = (
                    t,
                    fields["pulse.position"][j].numpy().tobytes(),
                    fields["pulse.amount"][j].numpy().tobytes(),
                )
                if signature not in fields_by_time:
                    fields_by_time[signature] = plane(fields, course, j, resolution)
                frames.append(
                    frame(t, j, fields, body, obs, decision, fields_by_time[signature])
                )
                state = decision.memory
                fields, body, _ = course.advance(fields, body, decision.actions, t)
            panels.append((label, frames))
        stable = world == "dusk"
        pair = comparison(
            "Escaping a familiar material in the dark"
            if stable
            else "Avoiding a material that now helps",
            *panels,
            periodic=True,
            extent=(test.task.side, test.task.side),
            metrics=("Recalled effect", "Match strength", "Move chance", "Net so far"),
            properties=(
                "Speed",
                "Motor",
                "Smell active",
                "Last outcome",
                "Records",
                *(f"Level {k + 1}" for k in range(4)),
                *(f"Drive {k + 1}" for k in range(4)),
            ),
            note="At tick 48 the body loses sight. The last injury left a chemical trail. "
            + (
                "The material still hurts."
                if stable
                else "All material effects reverse at the same tick."
            ),
        )
        pair.update(
            startTick=48,
            focusBody=0,
            restProperty=0,
            landmarks=[
                [0, "Birth"],
                [18, "Earlier gain"],
                [44, "Injury"],
                [48, "Darkness"],
                [49, "Different actions"],
                [54, "Contact feedback"],
                [60, "Next release"],
            ],
            guide=[
                "Follow body 0. Both panels have the same optical memories and use the same random action draws. The right panel reverses some coordinates of every odor key. Smell memories still work with other smells.",
                "The field is an observer map of log(1 + 4 × total concentration). Diamonds mark current surfaces. In the sensor menu choose Light 1–6 for ticks 0–47 or Compound 1–9 from tick 48. The inactive array shows zeros.",
                f"An injury arrives at tick 44. At tick 48 older releases of that material account for {100 * fraction:.3f}% of the concentration across the eight sites. The new surface has the same signature and has yet to leave a detectable trace.",
                "Compare recalled effect and move chance before the first action difference at tick 49. A negative reading recalls injury. The left body avoids contact. The right body receives "
                + ("another injury" if stable else "a gain")
                + " at tick 54.",
                f"In a separate run we removed the old matching trail at tick 48. This changed the left body's chance of moving at tick 49 from {100 * intact:.2f}% to {100 * cut:.2f}%. It first moved in the dark at tick {first} and still received no contact feedback through tick 54.",
                "The motor number is the upcoming decision, with 0 for rest. The arrow shows previous motion. Last outcome and net include completed decisions. The first two drives were trained to report recent gain and injury.",
                "Illustration chosen for the switch and a different outcome from 256 CPU histories, fit 167011, seed 167173, fifth history. The study includes all trials from independent seeds.",
            ],
        )
        items[world] = pair
    return items


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/nocturnal-view"))
    args = p.parse_args()
    torch.set_num_threads(2)
    catalog = []
    for name, item in recordings(args.root).items():
        filename = f"nocturnal-{name}.json"
        save(args.out / filename, item)
        catalog.append(
            {"file": filename, "title": item["name"], "group": "Individual learning"}
        )
    update_catalog(args.out, catalog, "nocturnal-")
