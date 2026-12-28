"""Finite fields of consumable surfaces independent of the observer’s motion."""

from __future__ import annotations

import torch

from alife.habitats import risk


def plan(cfg, law, layout, rng):
    """Use independent positions and headings. Never release a new surface."""
    if cfg.aim or cfg.period < cfg.steps:
        raise ValueError("A scattered field cannot aim or release new surfaces")
    data = risk.plan(cfg, law, layout, rng.fork("field"))
    # Reject a start in contact with the organism. Surface centers are otherwise
    # independent. The body may have to obtain food from outside the current view.
    draw = rng.fork("positions")
    start = data["plan.offset"]
    pending = torch.ones_like(data["plan.good"])
    for _ in range(64):
        candidate = cfg.side * (draw.uniform(*start.shape, dtype=start.dtype) - 0.5)
        start = torch.where(pending.unsqueeze(-1), candidate, start)
        pending = start.square().sum(-1) <= (cfg.radius + cfg.disc) ** 2
        if not pending.any():
            return {**data, "plan.offset": start}
    raise ValueError("Could not place all surfaces outside the body")


def shuffle(data, rng):
    """Permute contact effects while preserving their exact total per world."""
    effects = data["plan.good"]
    order = rng.uniform(*effects.shape).argsort(-1)
    return {**data, "plan.good": effects.gather(1, order)}
