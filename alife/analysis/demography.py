"""Per-world attribution of inheritance and demographic change."""

from __future__ import annotations

import torch

from alife.core import Population, Record, expand_to


def mean_living(value, pop: Population):
    """Zero placeholder for empty worlds. Filter size before averaging worlds."""
    alive = expand_to(pop.alive, value)
    return (value * alive).sum(1) / expand_to(pop.size.clamp_min(1), value[:, 0])


def change(before: Population, after: Population, record: Record, trait: str):
    """Split a change in the living mean of a fixed inherited trait.

    Each surviving adult contributes itself. Each successful parent contributes
    one child. Selection is split into births and deaths relative to the old
    mean. Transmission captures the deviation of newborns from accepted parents.
    This identity assumes a closed population and no change in surviving adults'
    genes. It is undefined at extinction, where all three outputs are set to zero.
    """
    return contributions(before, after, record, before.genes[trait], after.genes[trait])


def contributions(before, after, record, old, new):
    """Decompose explicit fixed trait arrays, including stacked scalar loci."""
    if old.shape != new.shape:
        raise ValueError("Incompatible trait shapes")
    deviation = old - mean_living(old, before).unsqueeze(1)
    n = expand_to(after.size, old[:, 0])

    def contribution(samples):
        return torch.where(n > 0, samples.sum(1) / n.clamp_min(1), 0.0)

    parent = expand_to(record.reproduced, old)
    death = expand_to(record.died, old)
    child = expand_to(record.newborn, new)
    return {
        "birth": contribution(parent * deviation),
        "death": contribution(-deviation * death),
        "transmission": contribution(new * child - old * parent),
    }
