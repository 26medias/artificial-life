"""A small, renderer-independent format for paired spatial recordings."""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from alife.core import State

FORMAT = "alife.xy.v1"


def rounded(x):
    return round(float(x), 5)


@dataclass(frozen=True)
class FieldLayer:
    """One observer's map and optional readings indexed in visible body order."""

    spec: dict
    pixels: str
    samples: list[list[float]]


def scalar_field(name, grid, *, limits, samples=None, span=None):
    """Store a display raster and the actual local readings separately.

    Supply a single [x, y] plane and optional [body, 1 + tips] readings.
    The first reading is at the center. Tips follow equal angles from +x
    toward +y in world coordinates. Image rows run along x.
    """
    low, high = limits
    if (
        not name
        or not isinstance(name, str)
        or len(name) > 1024
        or grid.ndim != 2
        or min(grid.shape) < 1
        or max(grid.shape) > 512
        or not (math.isfinite(low) and math.isfinite(high) and low < high)
        or not torch.isfinite(grid).all()
        or (samples is None) != (span is None)
    ):
        raise ValueError("Need a finite 2D field with a name and display range")
    spec = {"name": name, "cells": list(grid.shape), "range": [low, high]}
    # Quantization is confined to the display. The controller never sees it.
    raster = ((grid.detach().T - low) / (high - low)).clamp(0, 1).mul(255).round()
    pixels = base64.b64encode(bytes(raster.to(torch.uint8).flatten().tolist())).decode(
        "ascii"
    )
    readings = []
    if samples is not None:
        if (
            samples.ndim != 2
            or not 2 <= samples.shape[-1] <= 65
            or not torch.isfinite(samples).all()
            or not math.isfinite(span)
            or span <= 0
        ):
            raise ValueError("Expected a center and a finite receptor ring per body")
        spec.update(span=span, tips=samples.shape[-1] - 1)
        readings = [list(map(rounded, x)) for x in samples.detach().tolist()]
    return FieldLayer(spec, pixels, readings)


@dataclass(frozen=True)
class Frame:
    """Coordinates at the start of a tick, with optional upcoming decision data."""

    tick: int
    metrics: list[float]
    bodies: list[list]
    markers: list[list]
    layer: FieldLayer | None = None

    def row(self):
        return [self.tick, self.metrics, self.bodies, self.markers]


def observe(
    state: State,
    group: str,
    world: int,
    metrics,
    *,
    properties=(),
    markers=(),
    layer=None,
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
        layer,
    )


def comparison(name, left, right, *, extent, periodic, metrics, properties=(), note=""):
    """Two synchronized clips. Each clip is a (name, sequence of Frame) pair."""
    if len(extent) != 2 or min(extent) <= 0 or not metrics:
        raise ValueError("Specify two dimensions and at least one scalar metric")
    if not left[1] or [x.tick for x in left[1]] != [x.tick for x in right[1]]:
        raise ValueError("Both clips need the same nonempty timeline")
    start = left[1][0].layer
    field = start.spec if start else None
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
            layer = frame.layer
            if (layer.spec if layer else None) != field:
                raise ValueError("Both timelines need a consistent physical field")
            if layer and "tips" in field and len(layer.samples) != len(frame.bodies):
                raise ValueError("Supply one sensor array per recorded body")
        panel = {"title": title, "frames": [f.row() for f in frames]}
        if field:
            panel["layers"] = [[f.layer.pixels, f.layer.samples] for f in frames]
        panels.append(panel)
    return {
        "format": FORMAT,
        **({"field": field} if field else {}),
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
