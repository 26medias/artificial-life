"""Balanced two-level interventions on paired private histories."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations, product
from math import comb

import torch


def levels(groups):
    return tuple("".join(x) for x in product("+-", repeat=len(groups)))


def transplant(memory, groups: Mapping[str, tuple[str, ...]], level):
    """Choose the donor for each private group, pairing rows across two halves.

    The first half receives the specified combination and the second its
    complement. '+' denotes the first half of the original memory. All tensors
    must have identical batch length. This function never writes to the donor.
    """
    keys = [k for fields in groups.values() for k in fields]
    if not keys or len(set(keys)) != len(keys) or set(keys) != set(memory):
        raise ValueError("Partition every memory channel exactly once")
    if len(level) != len(groups) or set(level) - {"+", "-"}:
        raise ValueError("One donor sign per group required")
    sizes = {len(v) for v in memory.values()}
    if len(sizes) != 1 or (size := sizes.pop()) == 0 or size % 2:
        raise ValueError("Expected equally sized, nonempty paired batches")
    return {
        k: memory[k] if sign == "+" else memory[k].roll(size // 2, 0)
        for fields, sign in zip(groups.values(), level, strict=True)
        for k in fields
    }


def contrasts(values, groups):
    """Compute orthogonal contrasts on [2**k, independent paired samples, ...].

    Ordering is given by levels(). Main effects are positive minus negative
    means. Every contrast is twice the mean product of response and signed
    levels. The odd-order terms alone sum to the all-positive vs all-negative
    difference. No additivity assumption is needed.
    """
    order = levels(groups)
    if not groups or values.ndim < 2 or len(values) != len(order):
        raise ValueError("Supply every combination of at least one group")
    if not values.is_floating_point():
        values = values.double()
    names = tuple(groups)
    terms = [
        p for n in range(1, len(names) + 1) for p in combinations(range(len(names)), n)
    ]
    design = values.new_tensor([[1 if s == "+" else -1 for s in row] for row in order])
    matrix = torch.stack([design[:, term].prod(1) for term in terms])
    effects = torch.tensordot(matrix, values, dims=([1], [0])) * (2 / len(order))
    return {
        tuple(names[i] for i in term): v for term, v in zip(terms, effects, strict=True)
    }


def ordered_switches(values, groups):
    """Average each part's signed change from '+' to '-' over all switch orders.

    Pass rows in levels() order, with any batch and measurement axes. Each
    subset of j predecessors occurs in j! (n-j-1)! of the n! permutations.
    Keep the original axes, including individuals, in every returned value.
    The components sum to the final row minus the initial row.
    """
    names = tuple(groups)
    n = len(names)
    if (
        not n
        or len(set(names)) != n
        or values.ndim < 1
        or values.shape[0] != 2**n
        or values.is_complex()
    ):
        raise ValueError("Need a real outcome for every combination of distinct parts")
    x = values.double()
    result = {}
    for i, name in enumerate(names):
        bit = 1 << (n - i - 1)
        result[name] = sum(
            (x[mask | bit] - x[mask]) / (n * comb(n - 1, mask.bit_count()))
            for mask in range(len(values))
            if not mask & bit
        )
    return result
