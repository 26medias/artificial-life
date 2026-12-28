"""Replacement generations with explicit parent sampling and brood structure."""

from __future__ import annotations

import torch
from torch import Tensor

from .genetics import Genome
from .tensors import Channels, RandomStream, gather


def choose_parents(weights: Tensor, draws: Tensor, *, validate=True) -> Tensor:
    """Inverse cumulative sampling of parents within each world, with replacement.

    The last dimension of weights indexes potential parents. The last dimension
    of draws indexes offspring. Earlier dimensions may include treatments.
    """
    if (
        weights.ndim < 2
        or weights.ndim != draws.ndim
        or weights.shape[:-1] != draws.shape[:-1]
        or not weights.shape[-1]
        or not draws.shape[-1]
        or not weights.is_floating_point()
        or weights.device != draws.device
        or draws.dtype != weights.dtype
    ):
        raise ValueError("Expected nonempty compatible parent and offspring arrays")
    # Sampling in double precision bounds error for rare lineages.
    cdf = weights.double().cumsum(-1)
    total = cdf[..., -1:]
    if validate and not (
        (weights >= 0).all()
        and total.isfinite().all()
        and (total > 0).all()
        and ((draws >= 0) & (draws < 1)).all()
    ):
        raise ValueError(
            "Use finite nonnegative weights, positive totals and draws in [0,1)"
        )
    return torch.searchsorted(
        cdf / total, draws.double().contiguous(), right=True
    ).clamp_max(weights.shape[-1] - 1)


def paired_parents(weights: Tensor, draws: Tensor, co_parent: Tensor) -> Tensor:
    """Each true mask places two offspring of one parent in adjacent slots."""
    if (
        draws.shape[-1] % 2
        or co_parent.shape != draws[..., ::2].shape
        or co_parent.dtype != torch.bool
        or co_parent.device != draws.device
    ):
        raise ValueError("Provide one same-parent mask per pair of offspring")
    sampled = choose_parents(weights, draws)
    return pair(sampled, co_parent)


def pair(sampled: Tensor, co_parent: Tensor) -> Tensor:
    first, second = sampled[..., ::2], sampled[..., 1::2]
    return torch.stack((first, torch.where(co_parent, first, second)), -1).flatten(-2)


def offspring(
    genes: Channels,
    genome: Genome,
    weights: Tensor,
    *,
    rng: RandomStream,
    shared_parent=0.0,
) -> tuple[Channels, Tensor]:
    """A full generation from inherited channels only, with fresh mutation draws.

    Newborns inherit genes, never the parent's active memory or body. Use the
    habitat's development process to initialize those separately.
    """
    if weights.ndim != 2 or not 0 <= shared_parent <= 1 or weights.device != rng.device:
        raise ValueError("Expected one unstructured population in each parallel world")
    if any(
        v.shape[:2] != weights.shape or v.device != weights.device
        for v in genes.values()
    ):
        raise ValueError("Incompatible genotype")
    draws = rng.fork("parent").uniform(*weights.shape, dtype=weights.dtype)
    if shared_parent:
        mask = (
            rng.fork("siblings").uniform(*draws[:, ::2].shape, dtype=weights.dtype)
            < shared_parent
        )
        parents = paired_parents(weights, draws, mask)
    else:
        parents = choose_parents(weights, draws)
    inherited = genome.inherit(
        {k: gather(v, parents) for k, v in genes.items()}, rng.fork("genes")
    )
    return inherited, parents


def binary_offspring(carrier_share: Tensor, draws: Tensor, co_parent: Tensor) -> Tensor:
    """Marginalize parent identity for a single binary trait without mutation.

    Use the fraction of total reproductive weight held by carriers, not just
    the fraction of bodies. Corresponds to sorting carriers first in the full
    lottery. No other inherited state may matter. Leading axes can broadcast.
    """
    if (
        draws.shape[-1] % 2
        or co_parent.dtype != torch.bool
        or co_parent.shape[-1] != draws.shape[-1] // 2
    ):
        raise ValueError("One shared-parent draw per pair required")
    return pair(draws < carrier_share.unsqueeze(-1), co_parent)


def litters(
    genes: Channels,
    genome: Genome,
    weights: Tensor,
    *,
    rng: RandomStream,
    size: int,
    disperse: bool,
):
    """Choose one parent per litter and independently mutate all offspring.

    Optionally scatter the newborns *after* inheritance. With the same draws,
    a placement treatment changes neither the parents nor any newborn gene
    during this generation. The last return value maps placed slots to the
    original birth order.
    """
    if weights.ndim != 2 or size <= 0 or weights.shape[-1] % size:
        raise ValueError("Use a whole number of equal-sized litters per world")
    w, n = weights.shape
    quantiles = rng.fork("parent").uniform(w, n // size, dtype=weights.dtype)
    index = choose_parents(weights, quantiles).repeat_interleave(size, dim=1)
    fresh = genome.inherit(
        {k: gather(v, index) for k, v in genes.items()}, rng.fork("genes")
    )
    if disperse:
        order = rng.fork("placement").uniform(w, n).argsort(-1)
        return (
            {k: gather(v, order) for k, v in fresh.items()},
            gather(index, order),
            order,
        )
    return fresh, index, torch.arange(n, device=weights.device).expand(w, n)
