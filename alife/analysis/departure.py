"""First change of option along a controlled reference trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Departure:
    """Conditional probability of staying, survival and first departure mass.

    All arrays have time first. Where draws were provided, first counts
    decisions from one and uses length + 1 for a right-censored sequence.
    """

    stay: Tensor
    survival: Tensor
    mass: Tensor
    first: Tensor | None

    @property
    def cumulative(self):
        """Probability of having departed at or before each decision."""
        return 1 - self.survival


def first_departure(
    probabilities: Tensor, reference: Tensor, draws: Tensor | None = None
):
    """Measure first use of any option other than the specified one.

    Give [time, *batch, option] distributions recorded while forcing the
    reference index [*batch] throughout, updating all private state from
    the index actually executed. Keep the initial state and physical noise
    fixed. Future option draws must be independent uniform variates which
    influence subsequent state only through the chosen index.

    Products use continuous uniform interval widths, matching the stored
    precision of the cumulative boundaries in the categorical sampler.
    Optional [time, *batch] draws also give the realized first departure,
    with exact ties assigned to the next interval. Never apply the product
    to a free-running path that has already left the reference option.
    """
    p = probabilities
    if (
        p.ndim < 2
        or not p.is_floating_point()
        or not p.numel()
        or p.shape[-1] < 2
        or p.shape[1:-1] != reference.shape
        or reference.dtype != torch.long
        or p.device != reference.device
    ):
        raise ValueError("Supply time by batch by options and one reference per member")
    if (
        not p.isfinite().all()
        or (p < 0).any()
        or (p > 1).any()
        or (p.double().sum(-1) - 1).abs().max() > 1e-6
        or (reference < 0).any()
        or (reference >= p.shape[-1]).any()
    ):
        raise ValueError("Expected probability distributions and valid option indices")
    # The inverse CDF uses only the interior boundaries. The final option
    # absorbs any rounding error. Clamp cumulative overshoots at one.
    edge = p[..., :1]
    limits = torch.cat(
        (
            torch.zeros_like(edge),
            p[..., :-1].cumsum(-1).clamp_max(1),
            torch.ones_like(edge),
        ),
        -1,
    )
    index = reference.expand(p.shape[:-1]).unsqueeze(-1)
    low = limits.gather(-1, index).squeeze(-1)
    high = limits.gather(-1, index + 1).squeeze(-1)
    stay = high.double() - low.double()
    survival = stay.cumprod(0)
    prior = torch.cat((torch.ones_like(stay[:1]), survival[:-1]))
    first = None
    if draws is not None:
        if (
            draws.shape != p.shape[:-1]
            or draws.device != p.device
            or not draws.is_floating_point()
            or not draws.isfinite().all()
            or (draws < 0).any()
            or (draws >= 1).any()
        ):
            raise ValueError("Expected one draw in [0, 1) per decision")
        inside = (draws >= low) & (draws < high)
        first = 1 + inside.long().cumprod(0).sum(0)
    return Departure(stay, survival, prior * (1 - stay), first)
