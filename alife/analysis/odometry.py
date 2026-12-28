"""Reconstruct visits after matched interventions on self-motion memory."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.analysis import routes as r
from alife.analysis import sustenance as s
from alife.analysis import wayfinding as w
from alife.analysis.exploration import DESIGN
from alife.analysis.recurrence import paired_visits
from alife.habitats import wayfinding as h
from alife.learning.branches import PairedSegment, stack_worlds
from alife.learning.odometry import NOISE
from alife.neural.odometry import CONDITIONS, MotionController

ARMS = {k: (k, NOISE) for k in CONDITIONS} | {
    "exact": ("intact", 0.0),
    "noisy": ("intact", 0.12),
}
GROUP = h.GROUP
WINDOWS = (4, 8, 15, 32, 64)


def measure(before, step):
    record = step.records[GROUP]
    intake = record.events["absorbed"]
    body = step.state.groups[GROUP].body
    return torch.cat(
        (
            record.actions["motor"].unsqueeze(-1),
            intake.sum(-1, keepdim=True),
            intake,
            s.LEVELS * record.events["stores"],
            body["position"],
            record.events["disturbance"],
        ),
        -1,
    ).squeeze(1)


@torch.inference_mode()
def sample(
    model, mixture, network, terrain, seed, *, design=DESIGN, device="cpu", capture=0
):
    dimensions = len(terrain.shape)

    def simulation(arm):
        name, noise = ARMS[arm]
        brain = MotionController(
            model, network, terrain.actions, dimensions, condition=name
        )
        return h.build(terrain, mixture, brain, motion_noise=noise).to(device)

    first = simulation("intact").start(design.worlds, seed=seed)
    steady = replace(
        first,
        fields={
            **first.fields,
            "disturbed": torch.zeros_like(first.fields["disturbed"]),
        },
    )
    initial = stack_worlds([steady, first])
    layout = w.geometry(first)
    results = {name: {} for name in w.MOTION}
    for arm in ARMS:
        sim = PairedSegment(
            simulation(arm),
            measure,
            worlds=design.worlds,
            block=design.block,
            capture=capture,
        )
        _, trace = sim(initial, design.end)
        for name, part in zip(
            w.MOTION, trace.cpu().split(design.worlds, 1), strict=True
        ):
            noise = w.quantum(part[..., 6 + dimensions :])
            if name == "steady":
                if noise.any():
                    raise ValueError("Unscheduled disturbance")
            else:
                gust = w.pack_disturbance(noise)
                if layout.setdefault("disturbance", gust) != gust:
                    raise ValueError("Movement disturbances are unpaired")
            results[name][arm] = {
                "motor": r.encode(part[..., 0].T),
                "effects": s.digest(part[..., 1:6]),
                "positions": w.position_digest(
                    w.quantum(part[..., 6 : 6 + dimensions])
                ),
            }
    return {"layout": layout, "records": results}


def statistics(effects, design):
    intake = effects[..., 1:3]
    result = s.metrics(effects, design, None)
    result["found"] = s.acquisition(intake, design.period, exclusive=False)["both"]
    # Short trials used to verify the archive have a shorter complete window.
    late = intake[len(intake) // 2 :]
    horizon = min(WINDOWS[-1], len(late) - 1)
    windows = tuple(t for t in WINDOWS if t < horizon) + (horizon,)
    result.update(
        {
            "visits." + k: v
            for k, v in paired_visits(late, horizon=horizon, windows=windows).items()
        }
    )
    return result


def check_prefix(motors, receipt):
    """No accumulated vector can affect movement before a pulse and another step."""
    baseline = motors["intact"]
    if any(not r[0].equal(baseline[0]) for r in motors.values()):
        raise ValueError("Newborn movements do not share the same draw")
    possible = torch.zeros_like(baseline, dtype=torch.bool)
    possible[2:] = receipt[:-2].any(-1).long().cumsum(0) > 0
    for key in ("erase", "reverse"):
        if ((motors[key] != baseline) & ~possible).any():
            raise ValueError(
                "Movement changed before a directional record was available"
            )


def inspect(data, terrain, design=DESIGN):
    layout = w.board(data["layout"], terrain, design)
    if set(data["records"]) != set(w.MOTION):
        raise ValueError("Missing movement comparison")
    results = {}
    for motion, arms in data["records"].items():
        if set(arms) != set(ARMS):
            raise ValueError("Missing motion intervention")
        metrics, commands = {}, {}
        for arm, raw in arms.items():
            commands[arm], effects = w.recover(
                raw, layout, terrain, design, motion == "disturbed"
            )
            if arm == "intact":
                receipt = effects[..., 1:3]
            metrics[arm] = statistics(effects, design)
        check_prefix(commands, receipt)
        for arm, row in metrics.items():
            prefix = f"{motion}.{arm}."
            results.update({prefix + k: v for k, v in row.items()})
            if arm == "intact":
                continue
            for k in (
                "late_reserve",
                "late_supplied",
                "reserve",
                "found",
                "visits.same",
                "visits.other",
            ):
                x, y = metrics["intact"][k], row[k]
                results[f"{motion}.intact-{arm}.{k}"] = (
                    None if x is None or y is None else x - y
                )
    return results
