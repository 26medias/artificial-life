"""Intervene on the optical velocity of one body without changing the body."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from alife.habitats.pursuit import AngularEye
from alife.spatial import normalize


class ApparentTurn(AngularEye):
    """Rotate one surface's motion before casting the egocentric images.

    The surface is addressed by its slot in the observing population. The
    observer's own basis, velocity, and self-exclusion remain unchanged.
    """

    def __init__(self, cfg, source, radians):
        super().__init__(cfg)
        if not 0 <= source < cfg.count or not math.isfinite(radians):
            raise ValueError("Use a valid source and finite optical rotation")
        self.source = source
        self.angle = radians

    def surfaces(self, state, group, rng):
        items, index = super().surfaces(state, group, rng)
        target = index[:, self.source : self.source + 1, None].expand(-1, -1, 2)
        motion = items.velocity.gather(1, target)
        x, y = motion.unbind(-1)
        c, s = math.cos(self.angle), math.sin(self.angle)
        rotated = torch.stack([c * x - s * y, s * x + c * y], dim=-1)
        return replace(
            items, velocity=items.velocity.scatter(1, target, rotated)
        ), index


def receivers(positive, negative, source, speed, angle):
    """Check the two exposures. Count changed rays for each receiver."""
    a, b = positive.observations, negative.observations
    if a.keys() != b.keys() or any(
        not torch.equal(a[k], b[k]) for k in a if k != "motion"
    ):
        raise ValueError("A non-motion signal changed")
    difference = (a["motion"] - b["motion"]).norm(dim=-1)
    changed = difference > 0
    expected = changed.to(difference.dtype) * (2 * speed * math.sin(angle))
    if (
        changed[:, source].any()
        or (changed & ~a["present"]).any()
        or not torch.allclose(difference, expected, atol=1e-6, rtol=1e-5)
    ):
        raise ValueError("Inconsistent optical velocity intervention")
    hits = changed.sum(-1)
    for k, command in positive.actions.items():
        if ((hits == 0) & (command != negative.actions[k])).any():
            raise ValueError("A body turned without receiving the signal")
    return hits


def response(before, positive, negative, source, angle):
    """Signed following and total response relative to a two-sided rotation.

    Inputs are [world, body, 2] arrays of nonzero propulsive velocities.
    The reference direction is the source heading before the intervention.
    """
    if (
        before.ndim != 3
        or before.shape[-1] != 2
        or any(t.shape != before.shape for t in (positive, negative))
        or not 0 < angle < math.pi / 2
        or not 0 <= source < before.shape[1]
    ):
        raise ValueError("Use planar cohorts and a positive acute rotation")
    x, y = normalize(before[:, source, :]).unbind(-1)
    normal = torch.stack([-y, x], -1)
    difference = (normalize(positive) - normalize(negative)) / (2 * math.sin(angle))
    return torch.stack(
        ((difference * normal[:, None, :]).sum(-1), difference.norm(dim=-1)), -1
    )
