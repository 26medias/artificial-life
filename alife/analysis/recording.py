"""A small, renderer-independent format for paired spatial recordings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from alife.core import State

FORMAT = "alife.xy.v1"


def rounded(x):
    return round(float(x), 5)


@dataclass(frozen=True)
class Frame:
    """Coordinates at the start of a tick, with optional upcoming decision data."""

    tick: int
    metrics: list[float]
    bodies: list[list]
    markers: list[list]

    def row(self):
        return [self.tick, self.metrics, self.bodies, self.markers]


def observe(
    state: State, group: str, world: int, metrics, *, properties=(), markers=()
):
    """Sample one population without accessing the controller or renderer.

    Each property is a scalar per [world, slot]. Markers are physical points
    with an associated radius and orientation. The output is intended for
    inspection and rounds floating values. Use checkpoints for exact replay.
    """
    pop = state.groups[group]
    b = pop.body
    active = pop.alive[world]
    xy = b["position"][world, active]
    if xy.shape[-1] != 2:
        raise ValueError("Project higher-dimensional trajectories explicitly")
    if "heading" in b:
        angle = b["heading"][world, active]
    else:
        velocity = b["velocity"][world, active]
        angle = torch.atan2(velocity[:, 1], velocity[:, 0])
    physical = torch.cat(
        [
            xy,
            b["radius"][world, active, None],
            torch.atan2(angle.sin(), angle.cos())[:, None],
            *(x[world, active, None].to(xy) for x in properties),
        ],
        -1,
    )
    rows = [
        [uid, *map(rounded, values)]
        for uid, values in zip(
            pop.uid[world, active].tolist(), physical.detach().tolist(), strict=True
        )
    ]
    return Frame(
        state.tick,
        list(map(rounded, metrics)),
        rows,
        [list(map(rounded, p)) for p in markers],
    )


def comparison(name, left, right, *, extent, periodic, metrics, properties=(), note=""):
    """Two synchronized clips. Each clip is a (name, sequence of Frame) pair."""
    if len(extent) != 2 or min(extent) <= 0 or not metrics:
        raise ValueError("Specify two dimensions and at least one scalar metric")
    if not left[1] or [x.tick for x in left[1]] != [x.tick for x in right[1]]:
        raise ValueError("Both clips need the same nonempty timeline")
    panels = []
    for title, frames in (left, right):
        if any(a.tick >= b.tick for a, b in zip(frames, frames[1:], strict=False)):
            raise ValueError("Frame times must be strictly increasing")
        for frame in frames:
            if (
                len(frame.metrics) != len(metrics)
                or any(len(row) != 5 + len(properties) for row in frame.bodies)
                or any(len(point) != 4 for point in frame.markers)
            ):
                raise ValueError("Invalid frame dimensions")
        panels.append({"title": title, "frames": [f.row() for f in frames]})
    return {
        "format": FORMAT,
        "name": name,
        "note": note,
        "extent": list(extent),
        "periodic": periodic,
        "metrics": list(metrics),
        "properties": list(properties),
        "panels": panels,
    }


def save(path: Path, pair):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(pair, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        + "\n"
    )
