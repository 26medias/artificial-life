"""Reusable reserves measured by a body and settled after its actions."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Reserves:
    """Energy can be replenished by food. Integrity repairs with time.

    One row per organism, two columns [energy, integrity]. Integrate all
    changes in a step before bounding the result. A zero in either store
    ends life. The final measurement is available to the observer even
    when the engine clears an empty slot.
    """

    capacity: int = 12
    strength: int = 12
    maintenance: int = 2
    repair: int = 1

    def __post_init__(self):
        if (
            any(type(x) is not int or x < 0 for x in vars(self).values())
            or min(self.capacity, self.strength) < 1
        ):
            raise ValueError("Use positive capacities and nonnegative basal rates")

    def start(self, layout, rng):
        """Independent uniform positive integer amounts in both stores."""
        amounts = rng.uniform(*layout.shape, 2, dtype=layout.dtype)
        return torch.stack(
            (
                (amounts[..., 0] * self.capacity).floor() + 1,
                (amounts[..., 1] * self.strength).floor() + 1,
            ),
            -1,
        )

    def sense(self, stores):
        if stores.ndim < 1 or stores.shape[-1] != 2:
            raise ValueError("Use an energy and an integrity store")
        return torch.stack(
            (stores[..., 0] / self.capacity, stores[..., 1] / self.strength), -1
        )

    def settle(self, stores, active, food, damage, *, effort=0.0):
        if (
            stores.shape != (*active.shape, 2)
            or active.dtype != torch.bool
            or food.shape != active.shape
            or damage.shape != active.shape
            or (torch.is_tensor(effort) and effort.shape != active.shape)
        ):
            raise ValueError("Supply separate intake and damage for each body")
        energy, health = stores.unbind(-1)
        fuel = (energy + food - self.maintenance - effort).clamp(0, self.capacity)
        tissue = (health + self.repair - damage).clamp(0, self.strength)
        next_stores = torch.stack((fuel, tissue), -1)
        alive = active & (fuel > 0) & (tissue > 0)
        return torch.where(active[..., None], next_stores, stores), alive
