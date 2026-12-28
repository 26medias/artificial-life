"""Separate past work by neighbors from simultaneous pressure on a cell."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.habitats.foraging import Foraging, Risks
from alife.habitats.grazing import metabolize


def resolve(cover, surface, own, recent, cells, active, *, restricted, window):
    """Settle feeding and count earlier arrivals without exposing identities.

    The public surface has two channels, stock and access. Private histories
    index the flattened cells separately per body. A body never gets the
    history of a previous occupant. This assay has no births or slot reuse.
    """
    if (
        own.shape != recent.shape
        or own.shape[:2] != cells.shape
        or active.shape != cells.shape
        or cells.dtype != torch.long
        or active.dtype != torch.bool
        or own.shape[0] != surface.shape[0]
        or own.shape[2] != surface.flatten(1, -2).shape[1]
    ):
        raise ValueError("Provide one contact and one surface history per body")
    target = cells[..., None]
    work = torch.zeros_like(own).scatter_(2, target, active[..., None].to(own.dtype))
    stock = surface[..., 0]
    pressure = work.sum(1).reshape_as(stock)
    public, unit = cover.settle(surface, pressure, pressure)
    count = pressure.flatten(1).gather(1, cells)
    supply = cover.replenish(stock).flatten(1)
    allotment = supply.gather(1, cells) / count.clamp_min(1)
    # Closing and saturation occur independently in each history.
    old = own * (1 - cover.closure)
    personal = (old + cover.wear * work).clamp_max(1)
    own_access = personal.gather(2, target).squeeze(2)
    current = (old.gather(2, target).squeeze(2) + cover.wear * count).clamp_max(1)
    request = (current * cover.rate) * active
    solo = torch.minimum(own_access * cover.rate, allotment) * active
    simultaneous = torch.minimum(request, allotment)
    shared = unit.flatten(1).gather(1, cells) * active
    if restricted:
        # Pressers can ask for different quantities. Sum over a fixed
        # ordering of bodies, avoiding unordered floating-point deposits.
        demand = (work * request[..., None]).sum(1)
        ratio = (supply / demand.clamp_min(torch.finfo(stock.dtype).tiny)).clamp_max(1)
        received = request * ratio.gather(1, cells)
        remaining = (supply - ratio * demand).clamp_min(0).reshape_as(stock)
        public = torch.stack((remaining, public[..., 1]), -1)
    else:
        received = shared
    prior = recent.gather(2, target).squeeze(2)
    visited = recent.amax(1).gather(1, cells) > 0
    arriving = active & (count == 1) & (prior == 0) & visited
    memory = torch.where(work.bool(), window, (recent - 1).clamp_min(0))
    fields = {"surface": public, "own": personal, "recent": memory}
    # This decomposition always refers to the actual path before allocating
    # scarce stock. On a restricted path these are hypothetical shared meals.
    observed = {
        "solo": solo,
        "together": simultaneous - solo,
        "earlier": shared - simultaneous,
        "public": shared,
        "arriving": arriving,
    }
    return fields, received, observed


class Openings(Foraging):
    """Foraging with an optional restriction on access left by others."""

    def __init__(
        self, arena, ground, cover, risks: Risks, *, restricted=False, window=8
    ):
        if (
            type(window) is not int
            or not 1 <= window <= 32767
            or type(restricted) is not bool
        ):
            raise ValueError("Use a positive recent window and a binary access setting")
        super().__init__(arena, ground, cover, risks)
        self.restricted = restricted
        self.window = window

    def start(self, layouts, rng):
        scene = super().start(layouts, rng)
        layout = layouts[self.name]
        cells = self.ground.cells**self.cfg.box.dim
        private = layout.full(self.cover.initial, cells)
        recent = layout.zeros(cells, dtype=torch.int16)
        return replace(scene, fields={**scene.fields, "own": private, "recent": recent})

    def feed(self, state, body, active, eligible):
        cells = self.grid.cell_index(body["position"])
        fields, received, observed = resolve(
            self.cover,
            state.fields["surface"],
            state.fields["own"],
            state.fields["recent"],
            cells,
            active,
            restricted=self.restricted,
            window=self.window,
        )
        result = metabolize(
            self.ground,
            body,
            received,
            eligible,
            lethal=self.cfg.lethal and self.risks.starvation,
        )
        return fields, replace(result, events={**result.events, **observed})
