"""Pair finite scenes and rebuild the physical contacts from archived commands."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.analysis import risk as archive
from alife.core import Layout, RandomStream
from alife.habitats import encounters, scatter
from alife.learning.risk import Course, Stimuli
from alife.spatial import circle

FIELDS = ("drift", "still", "inertial")
READOUTS = ("intact", "no_recall", "no_need", "no_vision")
CONTROLS = ("rest", "random")
SHUFFLED = ("shuffled", "shuffled_blocked")
ARMS = READOUTS + CONTROLS + SHUFFLED


def conditions(scene):
    base = replace(
        scene, side=5.2, surfaces=36, period=scene.steps, aim=False, inertia=0.0
    )
    return {
        "drift": base,
        "still": replace(base, slow=0.0, fast=0.0),
        "inertial": replace(base, inertia=0.8),
    }


def schedule(cfg, law, worlds, seed, index):
    """Hardware-independent initial states, assignments and matched draws."""
    layout = Layout(worlds, 1, torch.device("cpu"))
    rng = RandomStream(seed, layout.device, "scatter", str(index))
    plan = scatter.plan(cfg, law, layout, rng.fork("habitat"))
    swapped = scatter.shuffle(plan, rng.fork("shuffle"))
    draws = rng.fork("choices").uniform(cfg.steps, *layout.shape)
    return Stimuli(plan), Stimuli(swapped), draws


def control(arm, draws):
    if arm == "rest":
        return torch.zeros_like(draws, dtype=torch.long)
    if arm == "random":
        return (draws * 9).long()
    raise ValueError("Unknown movement control")


@torch.inference_mode()
def sample(brain, scene, law, layout, seed, index):
    result = {}
    for tag, cfg in conditions(scene).items():
        course = Course(cfg, law, layout.device)
        ordinary, shuffled, draws = schedule(cfg, law, layout.worlds, seed, index)
        first = course.begin(brain, ordinary.to(layout.device))
        alternate = course.begin(brain, shuffled.to(layout.device))
        draws = draws.to(layout.device)
        row = {}
        for arm in ARMS:
            state = alternate if arm in SHUFFLED else first
            if arm in CONTROLS:
                request = {"forced": control(arm, draws)}
            else:
                intervention = {"shuffled": "intact", "shuffled_blocked": "no_recall"}
                request = {"draws": draws, "intervention": intervention.get(arm, arm)}
            _, record = course.segment(
                brain, state, cfg.steps, diagnostics=True, **request
            )
            row[arm] = archive.pack(record)
        result[tag] = row
    return result


def paths(cfg, plan):
    """Positions and displacements of every disc, including after it is consumed."""
    fields = encounters.start(cfg, plan)
    x = fields["surfaces.position"]
    velocity = fields["surfaces.velocity"]
    positions = []
    for _ in range(cfg.steps):
        positions.append(x)
        x, _ = cfg.box.move(x, velocity)
    return torch.stack(positions), velocity


def verify_contacts(cfg, plan, tracks, row):
    """Replay thrust and inertia without running the eye, brain or reserve law."""
    targets, drift = tracks
    position = plan["plan.origin"]
    velocity = torch.zeros_like(position)
    directions = torch.cat((torch.zeros(1, 2), circle(8)))
    thrust = directions[row["command"]] * cfg.thrust
    route, motion = [], []
    for requested in thrust.unbind():
        route.append(position)
        velocity = cfg.inertia * velocity + (1 - cfg.inertia) * requested[:, None]
        position, velocity = cfg.box.move(position, velocity)
        motion.append(velocity)
    relative = targets - torch.stack(route)
    speed = drift - torch.stack(motion)
    distance = encounters.swept(cfg.box, relative, speed)
    radius = distance.new_tensor(cfg.radius) + cfg.disc
    hit = (distance <= radius.square()) & row["active"].unsqueeze(-1)
    # Each center can be consumed once, even when travel would cross it again.
    new = hit & hit.cumsum(0).eq(1)
    if not torch.equal(new.sum(-1), row["meals"]) or not torch.equal(
        (new & ~plan["plan.good"]).sum(-1), row["injuries"]
    ):
        raise ValueError("Intake or injury disagrees with the recorded motion")


def inspect(raw, mode, scene, law, worlds, seed, index):
    if set(raw) != set(FIELDS):
        raise ValueError("Incomplete transfer fields")
    summary = {}
    for name, cfg in conditions(scene).items():
        arms = raw[name]
        if set(arms) != set(ARMS):
            raise ValueError("Missing intervention")
        if mode == "unfelt" and arms["no_need"] != arms["intact"]:
            raise ValueError("The reserve-blind controller used reserve readings")
        base, alternate, draws = schedule(cfg, law, worlds, seed, index)
        initial = base.fields["plan.reserves"][:, 0].long()
        tracks = paths(cfg, base.fields)
        stats, rows = {}, {}
        for arm, encoded in arms.items():
            row = archive.unpack(encoded, initial, cfg.steps, cfg, law)
            data = alternate if arm in SHUFFLED else base
            if arm in CONTROLS:
                actions = control(arm, draws).squeeze(-1)
                if not torch.equal(actions * row["active"], row["command"]):
                    raise ValueError("A designed control changed its assigned actions")
            verify_contacts(cfg, data.fields, tracks, row)
            measures = archive.measure(row)
            measures["contact"] = measures["meals"].gt(0).long()
            stats[arm] = measures
            rows[arm] = row
            for k, value in measures.items():
                summary[f"{name}.{arm}.{k}"] = value.sum().item()
        for key in ("no_recall", *SHUFFLED):
            archive.through_contact(rows["intact"], rows[key])
        for arm in (*READOUTS[1:], *CONTROLS):
            for key in ("lifetime", "survived", "contact"):
                delta = stats["intact"][key] - stats[arm][key]
                summary[f"{name}.intact-{arm}.{key}"] = delta.sum().item()
        for key in ("lifetime", "survived", "meals", "injuries"):
            paired = stats["intact"][key] - stats["no_recall"][key]
            control_gap = stats["shuffled"][key] - stats["shuffled_blocked"][key]
            summary[f"{name}.shuffled_gain.{key}"] = control_gap.sum().item()
            summary[f"{name}.specific.{key}"] = (paired - control_gap).sum().item()
    return summary
