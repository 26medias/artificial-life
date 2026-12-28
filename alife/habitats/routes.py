"""Two spatially distinct motions and a network with the same sensory contract."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from alife.core import (
    Body,
    Engine,
    Founders,
    Habitat,
    Initial,
    Organism,
    Outcome,
    Resolution,
    Sensor,
    gather,
)
from alife.spatial import Box, Grid

GROUP = "explorer"


@dataclass(frozen=True)
class Space:
    """A periodic lattice of sensor sites or a directed cycle plus shortcuts."""

    shape: tuple[int, ...]
    ports: int = 0

    def __post_init__(self):
        if (
            not self.shape
            or any(type(k) is not int or k < 2 for k in self.shape)
            or type(self.ports) is not int
            or self.ports < 0
            or self.ports
            and len(self.shape) != 1
        ):
            raise ValueError("Use a lattice with positive extents or a network")

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def actions(self):
        return self.ports or 2 * len(self.shape)

    @property
    def grid(self):
        return (
            None
            if self.ports
            else Grid(Box(tuple(float(k) for k in self.shape), True), self.shape)
        )


SPACES = {
    "plane": Space((5, 5)),
    "volume": Space((3, 3, 3)),
    "network": Space((24,), 3),
}


class Contact(Sensor):
    """Measure only local material, recent intake and internal levels."""

    def __init__(self, space, noise):
        super().__init__()
        if not math.isfinite(noise) or noise < 0:
            raise ValueError("Expected nonnegative sensory noise")
        self.grid = space.grid
        self.noise = noise

    def forward(self, state, group, rng):
        body = state.groups[group].body
        site = (
            body["site"]
            if self.grid is None
            else self.grid.cell_index(body["position"])
        )
        texture = gather(state.fields["texture"], site)
        reading = texture + self.noise * rng.normal(*texture.shape, dtype=texture.dtype)
        return {
            "texture": reading,
            "intake": body["intake"],
            "internal": body["stores"],
        }


class Stepper(Body):
    def __init__(self, dimensions):
        super().__init__()
        axes = torch.eye(dimensions)
        self.register_buffer("axes", torch.cat((axes, -axes)))

    def forward(self, body, actions, genes, rng):
        signed = body["wiring"].gather(-1, actions["motor"].unsqueeze(-1)).squeeze(-1)
        return {"displacement": self.axes[signed]}


class Switch(Body):
    def forward(self, body, actions, genes, rng):
        return {"port": body["wiring"].gather(-1, actions["motor"].unsqueeze(-1))}


class Sites(Habitat):
    """Stationary, independent samples and two immediately renewed substances."""

    def __init__(self, space, mixture, *, textures=None, maintenance=0.0):
        super().__init__()
        if (
            mixture.ndim != 2
            or min(mixture.shape) < 1
            or not mixture.is_floating_point()
            or not mixture.isfinite().all()
            or textures is not None
            and (type(textures) is not int or not 1 <= textures <= space.size)
        ):
            raise ValueError(
                "Use a finite mixing matrix and an optional positive texture count"
            )
        self.space, self.grid, self.textures = space, space.grid, textures
        if not 0 <= maintenance <= 1:
            raise ValueError("Maintenance must be a fraction of a full store")
        self.maintenance = maintenance
        self.register_buffer("mixing", mixture.detach().clone())

    def start(self, layouts, rng):
        layout = layouts[GROUP]
        space = self.space
        n, w = space.size, layout.worlds

        def draw(name, *shape):
            return rng.fork(name).uniform(*shape, dtype=layout.dtype)

        sites = torch.arange(n, device=layout.device)
        marked = draw("nutrients", w, n).argsort(-1)[:, :2]
        supply = (sites[None, :, None] == marked[:, None, :]).to(layout.dtype)
        material = 2 * draw("background", w, n, self.mixing.shape[-1]) - 1
        texture = material @ self.mixing.T
        if self.textures is not None:
            assignment = (draw("reuse", w, n) * self.textures).long()
            texture = gather(texture, assignment)
        fields = {"texture": texture, "supply": supply}
        body = {
            "wiring": draw("wiring", *layout.shape, space.actions).argsort(-1),
            "stores": layout.full(1.0, 2),
            "intake": layout.zeros(2),
        }
        if self.grid is None:
            cycle = ((sites + 1) % n)[None, :, None].expand(w, -1, -1)
            others = draw("paths", w, n, space.ports - 1).argsort(1)
            fields["paths"] = torch.cat((cycle, others), -1)
            body["site"] = (draw("start", *layout.shape) * n).long()
        else:
            shape = material.new_tensor(space.shape)
            body["position"] = (
                draw("start", *layout.shape, len(space.shape)) * shape
            ).floor() + 0.5
        return Initial(fields, {GROUP: Founders(layout.founders(), body)})

    def forward(self, state, intents, rng):
        pop = state.groups[GROUP]
        body, intent = pop.body, intents[GROUP]
        if self.grid is None:
            paths = gather(state.fields["paths"], body["site"])
            site = paths.gather(-1, intent["port"]).squeeze(-1)
            location = {"site": site}
        else:
            position = self.grid.box.move(body["position"], intent["displacement"])[0]
            site = self.grid.cell_index(position)
            location = {"position": position}
        intake = gather(state.fields["supply"], site)
        available = body["stores"]
        if self.maintenance:
            available = (available - self.maintenance).clamp_min(0)
        stores = (available + intake).clamp_max(1)
        changed = {**body, **location, "intake": intake, "stores": stores}
        outcome = Outcome(
            changed,
            pop.alive,
            events={"arrival": site, "absorbed": intake, "stores": stores},
        )
        return Resolution(state.fields, {GROUP: outcome})


def build(
    space,
    mixture,
    brain,
    *,
    noise=0.035,
    textures=None,
    slots=1,
    debug=False,
    maintenance=0.0,
):
    habitat = Sites(space, mixture, textures=textures, maintenance=maintenance)
    body = Switch() if space.ports else Stepper(len(space.shape))
    return Engine(
        habitat,
        {GROUP: Organism(slots, Contact(space, noise), brain, body)},
        debug=debug,
    )
