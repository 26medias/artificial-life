"""Movement in populations where bodies can rest, be born and die."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from alife.spatial import Box, normalize


@dataclass(frozen=True)
class Travel:
    radius: float
    diameter: float
    mature: int
    window: int
    displacement: float
    cosine: float

    def __post_init__(self):
        if (
            self.mature < 0
            or self.window < 1
            or not -1 <= self.cosine <= 1
            or any(
                not isfinite(x) or x <= 0
                for x in (self.diameter, self.radius, self.displacement)
            )
        ):
            raise ValueError("Expected positive lengths, a time window and a cosine")


def _sum_windows(x, length):
    cumulative = x.cumsum(0, dtype=torch.int32 if x.dtype == torch.bool else None)
    prefix = torch.cat((torch.zeros_like(cumulative[:1]), cumulative[:-length]))
    return cumulative[length - 1 :] - prefix


def _neighborhood(box, position, uid, age, rule):
    eligible = (uid >= 0) & (age >= rule.mature)
    pair = (
        eligible[..., None]
        & eligible[..., None, :]
        & (uid[..., None] != uid[..., None, :])
    )
    delta = box.displacement(position.unsqueeze(-2) - position.unsqueeze(-3))
    d2 = delta.square().sum(-1)
    near = pair & (d2 < rule.radius**2)
    return eligible, pair, d2, near


def _block(box, position, movement, uid, age, rule):
    eligible, pair, d2, near = _neighborhood(box, position, uid, age, rule)
    nearest = d2.masked_fill(~pair, torch.inf).amin(-1).sqrt()
    has_peer = nearest.isfinite()
    moving = movement.square().sum(-1) > 0
    active = pair & moving[..., None] & moving[..., None, :]
    local = active & near

    unit = normalize(movement)
    dot = unit @ unit.transpose(-1, -2)
    baseline = (dot * active).sum((-1, -2)) / active.sum((-1, -2)).clamp_min(1)
    count = local.sum((-1, -2))
    values = {
        "adults": eligible.sum((0, 2)),
        "movers": (eligible & moving).sum((0, 2)),
        "has_peer": has_peer.sum((0, 2)),
        "distance": nearest.masked_fill(~has_peer, 0).sum((0, 2), dtype=torch.float64),
        "pairs": pair.sum((0, 2, 3)),
        "near": near.sum((0, 2, 3)),
        "overlap": (pair & (d2 < rule.diameter**2)).sum((0, 2, 3)),
        "local": count.sum(0),
        "aligned": (dot * local).sum((0, 2, 3), dtype=torch.float64),
        "permuted": (baseline * count).sum(0, dtype=torch.float64),
    }

    joint, triangle = _travel(movement, uid, eligible, near, rule)
    for label, mask in (("pair", joint), ("trio", triangle)):
        windows = mask.any((-1, -2))
        values[label + "_windows"] = windows.sum(0)
        values[label + "_worlds"] = windows.any(0).long()
    return values


def _travel(movement, uid, eligible, near, rule):
    length = rule.window
    net = _sum_windows(movement.double(), length)
    # Identity at both endpoints suffices under the runtime's monotonic ID
    # contract. Also check every adjacent transition to reject recycled IDs.
    stable = eligible
    if length > 1:
        stable = _sum_windows(uid[:-1] != uid[1:], length - 1) == 0
    travel = stable & (net.square().sum(-1) >= rule.displacement**2)
    direction = normalize(net)
    coherent = direction @ direction.transpose(-1, -2) >= rule.cosine
    together = _sum_windows(near, length) == length
    joint = together & coherent & travel[..., None] & travel[..., None, :]
    # The adjacency has a zero diagonal. A common neighbor of two connected
    # vertices completes a triangle, including in worlds with vacant slots.
    edge = joint.float()
    triangle = joint & (edge @ edge > 0)
    return joint, triangle


def travel_windows(box, position, movement, uid, age, rule):
    """Locate individual traveling pairs and edges belonging to a trio.

    Both boolean arrays have axes [window start, world, slot, slot]. Use
    movement_totals to reduce large recordings in smaller batches.
    """
    if len(uid) < rule.window:
        raise ValueError("Expected at least one complete travel window")
    eligible, _, _, near = _neighborhood(box, position, uid, age, rule)
    return _travel(movement, uid, eligible, near, rule)


def movement_totals(
    box: Box,
    position: Tensor,
    movement: Tensor,
    uid: Tensor,
    age: Tensor,
    rule: Travel,
    *,
    batch: int = 8,
):
    """Return additive totals per world. Pairs include both orders.

    Positions before each decision and unwrapped step vectors have shape
    [time, world, slot, dimension]. Use integer IDs and ages with negative
    IDs for vacancies. Never follow a slot through a change of occupant.
    The alignment control permutes headings only among active adults, within
    a world and tick. A world with no qualifying pair adds zero to both sums.
    """
    if (
        position.ndim != 4
        or position.shape[-1] != box.dim
        or position.shape != movement.shape
        or uid.shape != position.shape[:-1]
        or age.shape != uid.shape
        or min(uid.shape) < 1
        or uid.shape[0] < rule.window
        or batch < 1
        or not position.is_floating_point()
        or not movement.is_floating_point()
        or uid.is_floating_point()
        or age.is_floating_point()
    ):
        raise ValueError("Check trajectory layout, time window, integer IDs and ages")
    blocks = [
        _block(box, *slices, rule)
        for slices in zip(
            *(x.split(batch, dim=1) for x in (position, movement, uid, age)),
            strict=True,
        )
    ]
    return {k: torch.cat([block[k] for block in blocks]) for k in blocks[0]}


def movement_rates(totals, worlds):
    """Normalize pooled totals by eligible observations, preserving the pair weights."""
    if (
        worlds < 1
        or min(totals[k] for k in ("local", "has_peer", "adults", "pairs")) <= 0
    ):
        raise ValueError("Too few moving pairs to estimate travel")
    return {
        **{
            k: totals[k] / worlds
            for k in ("pair_windows", "trio_windows", "pair_worlds", "trio_worlds")
        },
        "adjacent": totals["near"] / totals["pairs"],
        "overlap": totals["overlap"] / totals["pairs"],
        "nearest": totals["distance"] / totals["has_peer"],
        "moving": totals["movers"] / totals["adults"],
        "alignment": totals["aligned"] / totals["local"],
        "chance": totals["permuted"] / totals["local"],
        "excess": (totals["aligned"] - totals["permuted"]) / totals["local"],
    }
