"""A recurrent update at events, separate from a controller's motor clock."""

from __future__ import annotations

import torch


def parameters(size: int) -> int:
    """An input-independent and an input-dependent affine map of private state."""
    if type(size) is not int or size < 1:
        raise ValueError("Provide a positive number of private values")
    return 2 * size * (size + 1)


def update(private, signal, weights):
    """Update all private values simultaneously using one scalar experience.

    For each output, the flat connections are A[row], c[row], b[row], B[row].
    The input may change the sign, strength and persistence of a previous
    signal. No outcome meaning or task-specific update rule lives here.
    """
    size = private.shape[-1]
    w = weights.unflatten(-1, (size, 2 * size + 2))
    memory = private.unsqueeze(-2)
    base = (w[..., :size] * memory).sum(-1) + w[..., size + 1]
    gain = (w[..., size + 2 :] * memory).sum(-1) + w[..., size]
    return torch.tanh(base + signal.unsqueeze(-1) * gain)


def readout(private, weights):
    """Map event state to any number of continuous modulating signals."""
    return (weights.unflatten(-1, (-1, private.shape[-1])) * private.unsqueeze(-2)).sum(
        -1
    )
