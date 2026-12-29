"""Opposed founder cohorts with no mutation and a check of every inheritance."""

from __future__ import annotations

import torch

from alife.core import FounderGenome, Genome, Trait, gather, select

LABEL = "lineage"


def compete(original, variant, *, founders, slots, reverse=False):
    """Split the first founder slots equally in each world.

    Each competing genotype is a mapping of locus names to tensors of
    [world, ...] values. The additional lineage locus is an observer label.
    Use controllers that ignore it. Consequences and private states belong
    to the caller’s body and habitat.
    """
    if (
        not original
        or original.keys() != variant.keys()
        or LABEL in original
        or not all(type(n) is int for n in (founders, slots))
        or not 2 <= founders <= slots
        or founders % 2
        or type(reverse) is not bool
    ):
        raise ValueError("Use matching loci and two equal founder cohorts")
    first = next(iter(original.values()))
    if first.ndim == 0 or not first.is_floating_point() or not len(first):
        raise ValueError("Supply a floating trait per world")
    side = torch.arange(slots, device=first.device) < founders // 2
    side = (side ^ reverse).expand(len(first), slots)
    traits = {LABEL: Trait(0, low=0, high=1)}
    initial = {LABEL: side.to(first.dtype)}
    for k, active in original.items():
        other = variant[k]
        if (
            not active.ndim
            or active.shape != other.shape
            or len(active) != len(first)
            or any(
                x.device != first.device or x.dtype != first.dtype
                for x in (active, other)
            )
            or not (active.isfinite().all() and other.isfinite().all())
        ):
            raise ValueError("Both cohorts must have compatible finite values")
        initial[k] = select(side, active[:, None], other[:, None])
        traits[k] = Trait(0, shape=tuple(active.shape[1:]))
    return FounderGenome(Genome(**traits), initial)


def compete_pairs(original, variant, *, slots, reverse=False):
    """Seed a contest with one matched pair per sampled donor.

    Each trait is [world, donor, ...]. The two halves of the occupied
    slots use the same donor order. Reversing the sides exchanges each
    pair of bodies and their observer labels, never the donor order.
    """
    if not original or original.keys() != variant.keys() or LABEL in original:
        raise ValueError("Use matching traits without a lineage label")
    first = next(iter(original.values()))
    if (
        first.ndim < 2
        or not all(first.shape[:2])
        or not first.is_floating_point()
        or type(slots) is not int
        or 2 * first.shape[1] > slots
        or type(reverse) is not bool
    ):
        raise ValueError("Reserve a pair of slots for each donor")
    worlds, count = first.shape[:2]
    idx = torch.arange(slots, device=first.device)
    side = ((idx < count) ^ reverse).expand(worlds, slots)
    traits = {LABEL: Trait(0, low=0, high=1)}
    initial = {LABEL: side.to(first.dtype)}
    for key, active in original.items():
        other = variant[key]
        if (
            active.shape[:2] != (worlds, count)
            or active.shape != other.shape
            or any(
                x.device != first.device or x.dtype != first.dtype
                for x in (active, other)
            )
        ):
            raise ValueError("Match the shapes and types of the two sets of donors")
        initial[key] = select(side, active[:, idx % count], other[:, idx % count])
        traits[key] = Trait(0, shape=tuple(active.shape[2:]))
    return FounderGenome(Genome(**traits), initial)


def members(pop):
    """Indicator for the original and the variant, in that order."""
    tag = pop.genes[LABEL]
    return pop.alive.unsqueeze(-1) & torch.stack((tag == 1, tag == 0), -1)


def invalid_inheritance(before, after, record):
    """Return one boolean per world, without a host synchronization.

    Check both newborn and continuing slots. A slot may lose one individual
    and gain another in the same tick, so link by identity before comparison.
    """
    new = record.newborn
    continuing = before.alive & ~record.died
    matches = (
        new[:, :, None]
        & record.reproduced[:, None, :]
        & (after.parent[:, :, None] == before.uid[:, None, :])
    )
    bad = (matches.sum(-1) != new).any(1) | (matches.sum(1) != record.reproduced).any(1)
    bad |= (after.alive != (new | continuing)).any(1) | (new & continuing).any(1)
    bad |= (continuing & (after.uid != before.uid)).any(1)
    bad |= (members(after).sum(-1) != after.alive).any(1)
    parent = matches.long().argmax(-1)
    for k, old in before.genes.items():
        expected = select(new, gather(old, parent), old)
        differs = (expected != after.genes[k]).reshape(*new.shape, -1).any(-1)
        bad |= (differs & after.alive).any(1)
    return bad
