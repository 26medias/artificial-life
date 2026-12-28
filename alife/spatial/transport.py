"""Impulse responses for linear tracer exchange between stationary sites."""

from __future__ import annotations

import torch
from torch import Tensor

from .fields import Grid


def impulse_response(
    grid: Grid,
    sources: Tensor,
    receivers: Tensor,
    steps: int,
    *,
    rate: float,
    decay: float = 0.0,
    linear: bool = True,
) -> Tensor:
    """Sample a unit pulse from each source after 1..steps diffusion updates.

    Channels retain separate sources only to compute linear superposition.
    Shape [lag-1, world, receiver, source]. Deposit before the first update.
    One world of fixed positions can provide a kernel shared across many trials.
    This method is inappropriate for moving endpoints or nonlinear chemistry.
    """
    if (
        sources.ndim != 3
        or receivers.ndim != 3
        or min(sources.shape[:2]) < 1
        or receivers.shape[1] < 1
        or sources.shape[0] != receivers.shape[0]
        or sources.shape[-1] != grid.box.dim
        or receivers.shape[-1] != grid.box.dim
        or sources.device != receivers.device
        or sources.dtype != receivers.dtype
        or not sources.is_floating_point()
        or steps < 1
    ):
        raise ValueError("Invalid stationary source or receptor geometry")
    w, n = sources.shape[:2]
    pulse = torch.eye(n, dtype=sources.dtype, device=sources.device).expand(w, n, n)
    field = grid.deposit(
        sources.new_zeros(w, *grid.shape, n), sources, pulse, linear=linear
    )
    values = []
    for _ in range(steps):
        field = grid.diffuse(field, rate, decay)
        values.append(grid.sample(field, receivers, linear=linear))
    return torch.stack(values)


def concentrations(kernel: Tensor, emissions: Tensor) -> Tensor:
    """Superpose earlier emissions into one local concentration per tracer.

    Emissions are time-major [time, world, source, channel]. The result is
    [world, receiver, channel] immediately after the latest diffusion update.
    """
    if (
        kernel.ndim != 4
        or emissions.ndim != 4
        or not 0 < len(emissions) <= len(kernel)
        or kernel.shape[1] not in (1, emissions.shape[1])
        or kernel.shape[-1] != emissions.shape[-2]
    ):
        raise ValueError("Incompatible transport kernel and emission history")
    response = kernel[: len(emissions)].flip(0)
    return (response @ emissions).sum(0)
