"""Linear tracer exchange with stationary sites or moving emitters."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .fields import Grid
from .geometry import Box


@dataclass(frozen=True)
class Plume:
    """Sum recent Gaussian pulses at receptors in a periodic space.

    The first retained release is one tick old. Its center follows the
    ambient medium, independently of subsequent source movement. Each
    axis has variance 2 * diffusivity * age. The quantity remaining is
    exp(-loss * age) before a cutoff at four standard deviations. Support
    must fit in one periodic image. Supply a finite history explicitly.
    """

    box: Box
    diffusivity: float = 0.025
    loss: float = 0.28

    def __post_init__(self):
        if (
            not self.box.periodic
            or not 0 < self.diffusivity < math.inf
            or not 0 <= self.loss < math.inf
        ):
            raise ValueError(
                "Use a periodic volume, positive diffusion and finite nonnegative loss"
            )

    def sample(
        self,
        positions: Tensor,
        quantities: Tensor,
        receptors: Tensor,
        *,
        flow: Tensor | None = None,
    ) -> Tensor:
        """Return [..., site, channel] after mixing all sources.

        Releases use [..., age, source, dimension] and [..., age, source,
        channel]. Receptors are [..., site, dimension]. A steady uniform
        ambient flow can be specified per batch as [..., dimension].
        """
        d = self.box.dim
        batch = positions.shape[:-3]
        if (
            positions.ndim < 3
            or positions.shape[-1] != d
            or min(positions.shape[-3:-1]) < 1
            or quantities.shape[:-1] != positions.shape[:-1]
            or quantities.shape[-1] < 1
            or receptors.ndim != len(batch) + 2
            or receptors.shape[:-2] != batch
            or receptors.shape[-1] != d
            or receptors.shape[-2] < 1
            or (flow is not None and flow.shape != (*batch, d))
            or not positions.is_floating_point()
            or any(
                t.dtype != positions.dtype or t.device != positions.device
                for t in (quantities, receptors, flow)
                if t is not None
            )
        ):
            raise ValueError("Use matching release histories and receptor geometry")
        steps = positions.shape[-3]
        if 4 * math.sqrt(2 * self.diffusivity * steps) > min(self.box.lengths) * 0.5:
            raise ValueError("Truncated pulse intersects multiple periodic images")
        ages = torch.arange(
            1, steps + 1, device=positions.device, dtype=positions.dtype
        )
        if flow is not None:
            positions = positions + flow[..., None, None, :] * ages[:, None, None]
        delta = receptors[..., :, None, None, :] - positions.unsqueeze(-4)
        r2 = self.box.displacement(delta).square().sum(-1)
        variance = 2 * self.diffusivity * ages[:, None]
        log_scale = (
            -self.loss * ages[:, None] - (d * 0.5) * (2 * math.pi * variance).log()
        )
        density = (log_scale - (0.5 * r2 / variance)).exp()
        kernel = density.masked_fill(r2 > 16 * variance, 0.0)
        return kernel.flatten(-2) @ quantities.flatten(-3, -2)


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


def concentrations(
    kernel: Tensor,
    emissions: Tensor,
    *,
    horizon: int | None = None,
    preserve_constant: bool = False,
) -> Tensor:
    """Superpose earlier emissions into one local concentration per tracer.

    Emissions are time-major [time, world, source, channel]. The result is
    [world, receiver, channel] immediately after the latest diffusion update.

    A finite horizon discards older deposits. Optionally rescale the retained
    response for every source-receiver pair to match continuous release at
    this tick. This requires that the retained kernel can reach each affected
    receptor. The check can synchronize accelerators. Use only for assays.
    """
    if (
        kernel.ndim != 4
        or emissions.ndim != 4
        or not 0 < len(emissions) <= len(kernel)
        or kernel.shape[1] not in (1, emissions.shape[1])
        or kernel.shape[-1] != emissions.shape[-2]
    ):
        raise ValueError("Incompatible transport kernel and emission history")
    response = kernel[: len(emissions)]
    if horizon is not None:
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("Use a positive integer horizon")
        kept = response[:horizon]
        if preserve_constant and len(kept) != len(response):
            mass = kept.sum(0)
            target = response.sum(0)
            if ((mass == 0) & (target != 0)).any():
                raise ValueError("A missing path cannot be rescaled")
            kept = kept * (target / mass.masked_fill(mass == 0, 1))
        response = kept
        emissions = emissions[-horizon:]
    response = response.flip(0)
    return (response @ emissions).sum(0)
