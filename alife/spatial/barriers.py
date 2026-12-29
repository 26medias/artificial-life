"""Solid, axis-aligned rectangles in a continuous 2D world."""

from __future__ import annotations

import torch


def intersects(x, y, dx, dy, blocks, padding=0.0):
    """Does a swept point meet any solid rectangle, including its boundary?

    The last two axes of blocks are rectangle and (cx, cy, half-width,
    half-height). All other axes broadcast against x. Padding expands both
    half-extents to model a moving square. The actual motion can be shorter
    than the obstacle, parallel, tangent, or a point of zero length.

    Use the three separating axes of a segment and a rectangle. This avoids
    dividing by zero on parallel rays and sees the whole path between tips.
    """
    cx, cy, width, height = blocks.unbind(-1)
    ux, uy = 0.5 * dx.unsqueeze(-1), 0.5 * dy.unsqueeze(-1)
    mx = x.unsqueeze(-1) + ux - cx
    my = y.unsqueeze(-1) + uy - cy
    w, h = width + padding, height + padding
    overlap = (mx.abs() <= w + ux.abs()) & (my.abs() <= h + uy.abs())
    cross = (mx * uy - my * ux).abs() <= w * uy.abs() + h * ux.abs()
    return (overlap & cross).any(-1)


def field(x, y, emitters):
    """Steady concentration from point emitters. Air crosses solid barriers.

    The final axes are emitter and (x, y, strength). A receptor measures the
    sum at its location, without access to individual emitters or their types.
    """
    cx, cy, strength = emitters.unbind(-1)
    d2 = (x.unsqueeze(-1) - cx).square() + (y.unsqueeze(-1) - cy).square()
    return torch.sum(strength / (1 + d2), dim=-1)
