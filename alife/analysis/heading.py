"""Reconstruct headings from physical histories without consulting a controller."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def references(movement, start, sources, bounds, intake, stores):
    """Before each movement, point toward two possible reference points.

    All positions and movements are fixed-point integers. Intake and stores
    are *after* each move. Zero denotes the initial position, so that a
    receipt on movement j puts the remembered endpoint at position j.
    """
    if movement.ndim != 3 or not movement.numel():
        raise ValueError("Use movement by time, individual and physical dimension")
    steps, worlds, dimensions = movement.shape
    if (
        start.shape != (worlds, dimensions)
        or sources.shape != (worlds, 2, dimensions)
        or bounds.shape != (dimensions,)
        or (bounds <= 0).any()
        or intake.shape != (steps, worlds, 2)
        or stores.shape != intake.shape
        or not intake.equal(intake.bool())
        or (stores < 0).any()
        or any(x.dtype != torch.long for x in (movement, start, sources, bounds))
    ):
        raise ValueError("Expected two supplies and a fixed-point physical history")
    moves = torch.arange(1, steps + 1, device=movement.device)[:, None, None]
    # Exclude the outcome of the movement we are about to measure.
    before = torch.cat((torch.zeros_like(stores[:1]), stores[:-1]))
    latest = (moves * intake).cummax(0).values
    previous = torch.cat((torch.zeros_like(latest[:1]), latest[:-1]))
    lower = before.argmin(-1)
    index = previous.gather(-1, lower.unsqueeze(-1)).squeeze(-1)
    person = torch.arange(worlds, device=movement.device)
    path = torch.cat((start[None], start + movement.cumsum(0)))
    back = path[index, person] - path[:-1]
    target = sources[person, lower] - path[:-1]
    nearest = (target + bounds // 2) % bounds - bounds // 2
    eligible = (
        (before[..., 0] != before[..., 1])
        & index.gt(0)
        & back.ne(0).any(-1)
        & nearest.ne(0).any(-1)
    )
    return back, nearest, eligible


def cosines(command, back, nearest, eligible):
    """Summarize intended headings, conditioning on decisions before action."""
    if (
        command.shape != back.shape
        or command.shape != nearest.shape
        or eligible.shape != command.shape[:-1]
        or eligible.dtype != torch.bool
        or not eligible.numel()
        or not command.ne(0).any(-1).all()
        or (eligible & (~back.ne(0).any(-1) | ~nearest.ne(0).any(-1))).any()
    ):
        raise ValueError("Use nonzero command and eligible reference vectors")
    disagree = eligible & ((back.double() * nearest.double()).sum(-1) < 0)
    action = F.normalize(command.double(), dim=-1)
    endpoint = (action * F.normalize(back.double(), dim=-1)).sum(-1)
    center = (action * F.normalize(nearest.double(), dim=-1)).sum(-1)

    def conditional(x, mask):
        return x[mask].double().mean().view(1) if mask.any() else None

    return {
        "eligible": eligible.double().mean().view(1),
        "disagree": conditional(disagree, eligible),
        "endpoint": conditional(endpoint, eligible),
        "center": conditional(center, eligible),
        "opposed_endpoint": conditional(endpoint, disagree),
        "opposed_center": conditional(center, disagree),
    }


def measure(motor, effects, layout, disturbed, *, begin):
    """Use intended movements for headings and actual movements for endpoints."""
    bounds, start, sources, vectors, noise = layout
    if type(begin) is not int or not 0 <= begin < len(motor):
        raise ValueError("Set begin to a zero-based decision in this history")
    person = torch.arange(motor.shape[1], device=motor.device)
    command = vectors[person, motor]
    movement = command + noise if disturbed else command
    back, nearest, eligible = references(
        movement, start, sources, bounds, effects[..., 1:3], effects[..., 3:5]
    )
    return cosines(command[begin:], back[begin:], nearest[begin:], eligible[begin:])
