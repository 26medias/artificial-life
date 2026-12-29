"""Keep or remove repeated sources without changing the sensory field."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.habitats import wayfinding as h
from alife.habitats.wayfinding import GROUP

BRANCHES = ("repeated", "nearest", "last")


def closest(origin, fields):
    """Index of the closest center in the infinite array, per source and axis."""
    offset = origin - fields["sources"]
    # One subject per world. Use the half-open range [-L/2,L/2) for
    # body minus center even when the two positions tie at a boundary.
    shift = torch.floor(offset.double() / fields["period"] + 0.5).long()
    return fields["tile"] + shift


def restrict(state, branch):
    """Keep a single instance of each kind, fixed at this fork for the rest of life."""
    if branch not in BRANCHES:
        raise ValueError("Unknown source distribution")
    if branch == "repeated":
        return state
    f = state.fields
    nearest = closest(state.groups[GROUP].body["position"], f)
    keep = (
        torch.where(f["visited"].unsqueeze(-1), f["last"], nearest)
        if branch == "last"
        else nearest
    )
    return replace(
        state, fields={**f, "limited": torch.ones_like(f["limited"]), "keep": keep}
    )


class Tiles(h.Sources):
    """Only the habitat sees tile crossings or knows which copy supplied a meal."""

    def start(self, layouts, rng):
        layout = layouts[GROUP]
        if layout.slots != 1:
            raise ValueError("Use one observer per independent terrain")
        first = super().start(layouts, rng)
        dim = self.box.dim
        period = self.box.size(first.fields["sources"]).long()
        return replace(
            first,
            fields={
                **first.fields,
                "period": period.expand(layout.worlds, 1, dim),
                "tile": layout.zeros(dim, dtype=torch.long),
                "last": layout.zeros(2, dim, dtype=torch.long).squeeze(1),
                "visited": layout.zeros(2, dtype=torch.bool).squeeze(1),
                "limited": layout.zeros(dtype=torch.bool),
                "keep": layout.zeros(2, dim, dtype=torch.long).squeeze(1),
            },
        )

    def supply(self, state, origin, move, position, entered):
        f = state.fields
        here = closest(origin, f)
        present = (~f["limited"]) | (f["keep"] == here).all(-1)
        meal = entered[:, 0] & present
        crossed = ((origin + move - position) / f["period"]).round().long()
        fields = {
            **f,
            "tile": f["tile"] + crossed,
            "visited": f["visited"] | meal,
            "last": torch.where(meal.unsqueeze(-1), here, f["last"]),
        }
        return fields, meal.unsqueeze(1)


class FixedSources(Tiles):
    """Keep the copy of each supply nearest the newborn, for its whole life."""

    def start(self, layouts, rng):
        initial = super().start(layouts, rng)
        fields = initial.fields
        start = initial.groups[GROUP].placement["position"]
        return replace(
            initial,
            fields={
                **fields,
                "limited": torch.ones_like(fields["limited"]),
                "keep": closest(start, fields),
            },
        )


def build(terrain, mixture, brain, *, motion_noise, debug=False, fixed_at_birth=False):
    habitat = FixedSources if fixed_at_birth else Tiles
    field = habitat(
        terrain, mixture, disturbed=True, translated=False, track_motion=True
    )
    return h.assemble(field, brain, 1, motion_noise, debug)
