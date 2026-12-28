"""Test a recurrent module with isolated, time-aligned input replacements."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Trace:
    """The state at index t precedes input t. States include the final update."""

    frames: torch.Tensor
    states: dict[str, torch.Tensor]


@torch.no_grad()
def record(module, initial, frames):
    """Replay a pure module that returns the next named tensor state."""
    if not initial or frames.ndim < 2 or not len(frames):
        raise ValueError("Supply a nonempty state and time-major inputs")
    rows = [initial]
    for x in frames.unbind(0):
        out = module(x, rows[-1])
        if out.keys() != initial.keys() or any(
            v.shape != initial[k].shape
            or v.dtype != initial[k].dtype
            or v.device != initial[k].device
            for k, v in out.items()
        ):
            raise ValueError("A recurrent state channel changed shape, device or type")
        rows.append(out)
    return Trace(
        frames.detach(), {k: torch.stack([r[k] for r in rows]) for k in initial}
    )


@dataclass(frozen=True)
class Response:
    lag: int
    reference: dict[str, torch.Tensor]
    changed: dict[str, torch.Tensor]


@torch.no_grad()
def replace_once(
    module, trace, substitute, *, horizon, start=0, restore=None
) -> Iterator[Response]:
    """Independently intervene at every origin and replay its original future.

    Supply a substitute matching the complete input tape. Each element of
    the new leading batch axis is a separate intervention time. The module
    must accept arbitrary independent leading axes. Both states at lag k
    are measured just after input t+k. The same origins contribute at every
    lag. Optionally restore named state channels immediately *before* an
    update, e.g. restore={3: ("pool",)}. No action or environmental dynamics
    are recomputed here.
    """
    frames = trace.frames
    n = len(frames) - start - horizon
    if (
        start < 0
        or horizon < 0
        or n < 1
        or substitute.shape != frames.shape
        or substitute.device != frames.device
        or substitute.dtype != frames.dtype
    ):
        raise ValueError(
            "Interventions require a compatible tape and at least one valid origin"
        )
    restore = {} if restore is None else restore
    if any(
        type(lag) is not int
        or not 0 <= lag <= horizon
        or not set(names) <= trace.states.keys()
        for lag, names in restore.items()
    ):
        raise ValueError("Restore only known channels within the measured interval")

    def original(offset):
        return {k: v.narrow(0, start + offset, n) for k, v in trace.states.items()}

    current = original(0)
    for lag in range(horizon + 1):
        if lag in restore:
            prior = original(lag)
            current = {**current, **{k: prior[k] for k in restore[lag]}}
        x = substitute if lag == 0 else frames
        current = module(x.narrow(0, start + lag, n), current)
        yield Response(lag, original(lag + 1), current)
