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
class ReceptorRing:
    """Measurements at equally spaced directions from +x toward +y."""

    spec: dict
    samples: list[list[float]]


def receptor_ring(name, readings, *, limits, center=False, relative=False):
    """Record local directional measurements without assuming a global map.

    Pass [visible body, direction]. If a center reading is present, put it
    first. Set relative when zero points along the body's heading. Limits
    describe the color scale only. Values are never clipped.
    """
    low, high = limits
    if (
        not isinstance(name, str)
        or not 1 <= len(name) <= 1024
        or type(center) is not bool
        or type(relative) is not bool
        or readings.ndim != 2
        or not 1 <= readings.shape[1] - int(center) <= 64
        or not torch.isfinite(readings).all()
        or not (math.isfinite(low) and math.isfinite(high) and low < high)
    ):
        raise ValueError(
            "Supply finite readings in visible body order and a display range"
        )
    spec = {
        "name": name,
        "range": [low, high],
        "tips": readings.shape[1] - int(center),
        "center": center,
        **({"relative": True} if relative else {}),
    }

    def compact(x):
        v = rounded(x)
        return int(v) if v.is_integer() else v

    return ReceptorRing(
        spec, [list(map(compact, x)) for x in readings.detach().tolist()]
    )


@dataclass(frozen=True)
class FieldLayer:
    """One observer's map and optional readings indexed in visible body order."""

    spec: dict
    pixels: str
    samples: list[list[float]]


def scalar_field(
    name, grid, *, limits, samples=None, span=None, center=True, relative=False
):
    """Store a display raster and the actual local readings separately.

    Supply a single [x, y] plane. By default the first sample is at the
    center and the others cycle from world +x toward +y. Disable center
    for an outer ring only. With relative=True the body's heading sets
    the direction of the first outer sample. Image rows run along x.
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
        or type(center) is not bool
        or type(relative) is not bool
        or (samples is None and (not center or relative))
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
            or not 1 <= samples.shape[-1] - int(center) <= 64
            or not torch.isfinite(samples).all()
            or not math.isfinite(span)
            or span <= 0
        ):
            raise ValueError("Expected a finite receptor ring per body")
        spec.update(span=span, tips=samples.shape[-1] - int(center))
        if not center:
            spec["center"] = False
        if relative:
            spec["relative"] = True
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
    rings: tuple[ReceptorRing, ...] = ()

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
    rings=(),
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
        tuple(rings),
    )


def population_rows(bodies, labels, count, *, parent_property=None):
    """Index independent populations or immutable types in a common timeline.

    Match each displayed row with its zero-based class. The class and count
    must be stable across frames. A parent link assumes clonal inheritance
    of that class, as when one population reproduces in a shared slot pool.
    """
    if type(count) is not int or not 1 <= count <= 32:
        raise ValueError("Use between one and 32 display types")
    rows = []
    for source, label in zip(bodies, labels, strict=True):
        if type(label) is not int or not 0 <= label < count:
            raise ValueError("Invalid display type")
        row = source.copy()
        row[0] = row[0] * count + label
        if parent_property is not None:
            if (
                type(parent_property) is not int
                or not 0 <= parent_property < len(row) - 5
            ):
                raise ValueError("Invalid parent property")
            parent = row[5 + parent_property]
            if parent < -1 or not float(parent).is_integer():
                raise ValueError("Use a parent identifier or -1 for founders")
            if parent >= 0:
                row[5 + parent_property] = int(parent) * count + label
        rows.append(row)
    return rows


def observe_populations(
    state: State,
    groups,
    world: int,
    metrics,
    *,
    properties=None,
    markers=(),
    rings=(),
    layer=None,
    parent_property=None,
):
    """Keep local identities distinct in a shared scene, including after death.

    Use a stable group order in every frame and in the population labels of
    comparison(). Supply rings in that order, omitting inactive bodies.
    Parent IDs in a declared property belong to the same population.
    """
    groups = tuple(groups)
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("Use a nonempty sequence of distinct population keys")
    if properties is None:
        properties = dict.fromkeys(groups, ())
    if (
        set(properties) != set(groups)
        or len({len(x) for x in properties.values()}) != 1
    ):
        raise ValueError("Use the same property layout for all populations")
    if parent_property is not None and not 0 <= parent_property < len(
        properties[groups[0]]
    ):
        raise ValueError("Invalid parent property")
    bodies = []
    for i, key in enumerate(groups):
        frame = observe(state, key, world, (), properties=properties[key])
        bodies.extend(
            population_rows(
                frame.bodies,
                [i] * len(frame.bodies),
                len(groups),
                parent_property=parent_property,
            )
        )
    return Frame(
        state.tick,
        list(map(rounded, metrics)),
        bodies,
        [list(map(rounded, p)) for p in markers],
        layer,
        tuple(rings),
    )


def comparison(
    name,
    left,
    right,
    *,
    extent,
    periodic,
    metrics,
    properties=(),
    note="",
    populations=(),
    optics=None,
):
    """Two synchronized clips. Each clip is a (name, sequence of Frame) pair."""
    if len(extent) != 2 or min(extent) <= 0 or not metrics:
        raise ValueError("Specify two dimensions and at least one scalar metric")
    if not left[1] or [x.tick for x in left[1]] != [x.tick for x in right[1]]:
        raise ValueError("Both clips need the same nonempty timeline")
    start = left[1][0].layer
    field = start.spec if start else None
    rings = [r.spec for r in left[1][0].rings]
    if (
        len(populations) > 32
        or not all(isinstance(k, str) and 1 <= len(k) <= 100 for k in populations)
        or len(set(populations)) != len(populations)
    ):
        raise ValueError("Give each population a distinct display name")
    if optics is not None and (
        set(optics) - {"relative"} != {"proximity", "present", "reach"}
        or type(optics.get("relative", True)) is not bool
        or any(type(optics[k]) is not int for k in ("proximity", "present", "reach"))
        or not 0 <= optics["reach"] < len(properties)
        or not 0 <= optics["proximity"] < len(rings)
        or not 0 <= optics["present"] < len(rings)
        or optics["proximity"] == optics["present"]
        or any(
            r["center"]
            or r["tips"] != rings[0]["tips"]
            or (r.get("relative") and not optics.get("relative", True))
            for r in rings
        )
    ):
        raise ValueError("Optical overlays require a common set of rays")
    if len(rings) > 16 or len({r["name"] for r in rings}) != len(rings):
        raise ValueError("Use at most 16 uniquely named receptor rings")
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
            if [r.spec for r in frame.rings] != rings or any(
                len(r.samples) != len(frame.bodies) for r in frame.rings
            ):
                raise ValueError(
                    "Match receptor rings to the visible bodies in every frame"
                )
            if optics is not None:
                near = frame.rings[optics["proximity"]].samples
                hit = frame.rings[optics["present"]].samples
                if any(
                    not 0 < row[5 + optics["reach"]] <= min(extent)
                    for row in frame.bodies
                ) or any(
                    s not in (0, 1) or not 0 <= p <= s
                    for a, b in zip(near, hit, strict=True)
                    for p, s in zip(a, b, strict=True)
                ):
                    raise ValueError(
                        "Invalid reach, return mask or normalized proximity"
                    )
        panel = {"title": title, "frames": [f.row() for f in frames]}
        if field:
            panel["layers"] = [[f.layer.pixels, f.layer.samples] for f in frames]
        if rings:
            panel["rings"] = [[r.samples for r in f.rings] for f in frames]
        panels.append(panel)
    return {
        "format": FORMAT,
        **({"populations": list(populations)} if populations else {}),
        **({"optics": dict(optics)} if optics is not None else {}),
        **({"field": field} if field else {}),
        **({"rings": rings} if rings else {}),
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
