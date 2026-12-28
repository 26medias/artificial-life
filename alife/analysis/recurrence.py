"""Measure the temporal spacing of events without censoring missed returns."""

from __future__ import annotations

import torch


def next_events(events, horizon):
    """For each moment, wait to each strictly later event, or horizon + 1.

    Rows without the complete observation window are omitted. Event traces
    have time first and any number of independent actors and channels.
    """
    if (
        events.ndim < 1
        or not events.numel()
        or type(horizon) is not int
        or not 0 < horizon < len(events)
        or not events.equal(events.bool())
    ):
        raise ValueError("Use binary events and a complete positive horizon")
    t = torch.arange(len(events), device=events.device).reshape(
        -1, *(1 for _ in events.shape[1:])
    )
    later = torch.where(events.bool(), t, len(events))
    future = later[1:].flip(0).cummin(0).values.flip(0)
    n = len(events) - horizon
    return (future[:n] - t[:n]).clamp_max(horizon + 1)


def paired_visits(events, *, horizon=64, windows=(4, 8, 15, 32, 64)):
    """Time from a visit to each of two kinds of later visit.

    Use one observation per channel activation with full follow-up.
    Simultaneous pairs contribute two starting observations. No visit at
    the same moment counts as a future event. Keep the number of visits
    and number of contributing actors alongside every conditional result.
    """
    if (
        events.ndim != 3
        or events.shape[-1] != 2
        or not windows
        or type(horizon) is not int
        or any(type(k) is not int or not 0 < k <= horizon for k in windows)
        or tuple(sorted(set(windows))) != tuple(windows)
    ):
        raise ValueError("Expected time, actor, two channels and ordered windows")
    wait = next_events(events, horizon)
    at = events[: len(wait)].bool()
    n = at.sum()
    actors = at.any(0).any(-1)
    result = {
        "events": n.double().view(1),
        "contributors": actors.double().mean().view(1),
        "both": at.any(0).all(-1).double().mean().view(1),
    }
    limits = wait.new_tensor(windows)
    for key, delays in (("same", wait), ("other", wait.flip(-1))):
        x = delays[at]
        result[key] = (x[:, None] <= limits).double().mean(0) if x.numel() else None
        result[key + "_capped"] = (
            x.clamp_max(horizon).double().mean().view(1) if x.numel() else None
        )
    return result
