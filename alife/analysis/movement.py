"""Collective movement statistics in a fixed census, in any spatial dimension."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from alife.spatial import Box, normalize


def connected_fraction(adjacency: Tensor):
    """Fraction in the largest component of a small undirected neighborhood graph."""
    n = adjacency.shape[-1]
    if n < 1 or adjacency.shape[-2] != n:
        raise ValueError("A nonempty square adjacency matrix is required")
    # Repeated squaring doubles covered shortest path length each pass.
    reachable = (
        adjacency.bool() | torch.eye(n, dtype=torch.bool, device=adjacency.device)
    ).float()
    for _ in range(math.ceil(math.log2(max(1, n - 1)))):
        reachable = (reachable @ reachable).clamp_max(1)
    return reachable.sum(-1).amax(-1) / n


def kinematics(
    box: Box, positions: Tensor, velocities: Tensor, *, radius=0.65, diameter=None
):
    """Snapshot statistics before time averaging. Every row must be occupied.

    Positions and nonzero velocities have shape [world, individual, dimension].
    Pair counts include both orders, excluding the diagonal. Subtracting
    mean all-pair similarity gives the expectation under random permutation
    of the observed headings over the same locations, with no sampling noise.
    Optionally measure violations of a common minimum separation. A fraction
    of bodies is counted, irrespective of how many other bodies they overlap.
    """
    n = positions.shape[1]
    if (
        positions.ndim != 3
        or n < 2
        or positions.shape != velocities.shape
        or radius <= 0
    ):
        raise ValueError("Need two or more moving bodies and a positive radius")
    relative = box.displacement(positions[:, :, None, :] - positions[:, None, :, :])
    distance = relative.square().sum(-1)
    diagonal = torch.eye(n, dtype=torch.bool, device=positions.device)
    distance = distance.masked_fill(diagonal, torch.inf)
    neighbors = distance < radius**2
    nearest, index = distance.min(-1)
    forward = normalize(velocities)
    similarity = forward @ forward.transpose(-1, -2)
    baseline = similarity.masked_fill(diagonal, 0.0).sum((1, 2)) / (n * (n - 1))
    local_total = (neighbors * similarity).sum((1, 2))
    pairs = neighbors.sum((1, 2))
    packing = {}
    if diameter is not None:
        if diameter <= 0:
            raise ValueError("Expected a positive diameter")
        for tolerance in (1, 10):
            inside = nearest < (diameter * (1 - tolerance / 100)) ** 2
            packing[f"overlap_{tolerance}pct"] = inside.to(positions.dtype).mean(1)
    return {
        **packing,
        "polarization": forward.mean(1).norm(dim=-1),
        "all_alignment": baseline,
        "nearest_alignment": similarity.gather(2, index[..., None]).mean((1, 2)),
        "nearest_distance": nearest.sqrt().mean(1),
        "mean_neighbors": pairs.to(positions.dtype) / n,
        "largest_component": connected_fraction(neighbors),
        "pairs": pairs,
        "local_sum": local_total,
        "excess_sum": local_total - pairs * baseline,
    }


def over_time(samples, travel: Tensor):
    """Time means per world, weighting local alignment by actual pair exposure.

    Travel is a per-world mean of unit propulsion vectors over both time and
    individuals. The norm distinguishes sustained translation from rotation.
    When no local pair exists, report the separate validity indicator.
    """
    if not samples:
        raise ValueError("Need at least one observation")
    totals = {k: torch.stack([v[k] for v in samples]).sum(0) for k in samples[0]}
    result = {"translation": travel.norm(dim=-1)}
    pairs = totals.pop("pairs")
    result["local_defined"] = pairs > 0
    for key, out in [("local_sum", "local_alignment"), ("excess_sum", "local_excess")]:
        result[out] = totals.pop(key) / pairs.clamp_min(1)
    result.update({k: t / len(samples) for k, t in totals.items()})
    return result


def travel_conditions(
    headings: Tensor,
    nearest: Tensor,
    components: Tensor,
    *,
    window: int,
    agreement: float,
    separation: float,
    progress: float,
    coverage: float,
):
    """Simultaneous criteria on the same tick and in the same world.

    Supply the mean unit heading [time, world, dimension]. Nearest distance
    and largest component fraction can cover a shorter final interval. Include
    at least window - 1 prior headings to avoid truncating the first window.
    """
    if (
        headings.ndim != 3
        or nearest.ndim != 2
        or nearest.shape != components.shape
        or headings.shape[1] != nearest.shape[1]
        or not nearest.numel()
        or window < 1
        or headings.shape[0] < len(nearest) + window - 1
        or not 0 <= agreement <= 1
        or not 0 <= progress <= 1
        or not 0 <= coverage <= 1
        or separation <= 0
    ):
        raise ValueError("Provide compatible histories and valid movement thresholds")
    rolling = headings.unfold(0, window, 1)[-len(nearest) :].mean(-1).norm(dim=-1)
    return {
        "aligned": headings[-len(nearest) :].norm(dim=-1) > agreement,
        "close": nearest < separation,
        "moving": rolling > progress,
        "connected": components >= coverage,
    }


def longest_streak(indicator: Tensor):
    """Longest consecutive run along the first (time) axis of a boolean mask."""
    if indicator.ndim < 1 or indicator.dtype != torch.bool or not len(indicator):
        raise ValueError("Supply at least one boolean observation")
    index = torch.arange(1, len(indicator) + 1, device=indicator.device)
    index = index.view(-1, *([1] * (indicator.ndim - 1)))
    last_false = index.masked_fill(indicator, 0).cummax(0).values
    return (index - last_false).amax(0)
