"""Interacting, unlike bodies in a continuous resource field."""

from __future__ import annotations

import math

import torch

from alife.core import Body, Founders
from alife.spatial import Grid, frame2d, normalize

from .resource import Budget, ResourceWorld


class Landscape(ResourceWorld):
    """Continuous motion over discrete, locally exhaustible resource stores."""

    def __init__(
        self,
        grid: Grid,
        founders: dict[str, int],
        budget: Budget | None = None,
        *,
        regrowth: float = 0.04,
        dispersal: float = 0.18,
        stock: float = 0.14,
    ):
        super().__init__(founders, budget or Budget(), regrowth=regrowth)
        self.grid = grid
        self.dispersal = dispersal
        self.stock = stock
        self.register_buffer(
            "lengths", torch.tensor(grid.box.lengths, dtype=torch.float32)
        )

    def initialize(self, layout, rng):
        noise = rng.uniform(layout.worlds, *self.grid.shape, 1, dtype=layout.dtype)
        # A slowly varying landscape, generated independently in each world.
        for _ in range(4):
            noise = self.grid.diffuse(noise, 0.4 / self.grid.box.dim)
        ceiling = self.stock * (0.05 + 1.9 * torch.sigmoid(23 * (noise - 0.5)))
        return {"ceiling": ceiling, "stock": ceiling.clone()}

    def place(self, layout, count, rng):
        position = (
            rng.uniform(*layout.shape, self.grid.box.dim, dtype=layout.dtype)
            * self.lengths
        )
        return Founders(
            layout.founders(count),
            {"position": position, "energy": layout.full(self.budget.founder_energy)},
        )

    def travel(self, fields, body, intent):
        pos, velocity = self.grid.box.move(body["position"], intent["velocity"])
        return {"position": pos, "velocity": velocity, "basis": intent["basis"]}

    def distribute(self, stock, moved, demand, keys):
        positions = torch.cat([moved[k]["position"] for k in keys], 1)
        request = torch.cat([demand[k] for k in keys], 1)
        remaining, gains = self.grid.share(stock, positions, request.unsqueeze(-1))
        split = gains.squeeze(-1).split([demand[k].shape[1] for k in keys], 1)
        return remaining, dict(zip(keys, split, strict=True))

    def disperse(self, fields, body, rng):
        pos = body["position"]
        offset = rng.normal(*pos.shape, dtype=pos.dtype) * self.dispersal
        return {"position": self.grid.box.move(pos, offset)[0]}


class Anchor(Body):
    """A rooted body. Its only motor ability is to open an intake aperture."""

    def __init__(
        self,
        material: tuple[float, ...] = (0.5,),
        *,
        radius=0.05,
        maintenance=0.004,
        uptake=0.023,
        aperture_cost=0.0007,
    ):
        super().__init__()
        self.register_buffer("material", torch.tensor(material, dtype=torch.float32))
        if min(maintenance, radius, uptake, aperture_cost) < 0:
            raise ValueError("Body costs, radius and uptake must be nonnegative")
        self.radius = radius
        self.maintenance = maintenance
        self.uptake = uptake
        self.aperture_cost = aperture_cost

    def develop(self, layout, placement, genes, rng):
        position = placement["position"]
        dim = position.shape[-1]
        if dim == 2:
            basis = frame2d(
                rng.uniform(*layout.shape, dtype=layout.dtype) * 2 * math.pi
            )
        else:
            basis = torch.eye(dim, device=layout.device, dtype=layout.dtype).expand(
                *layout.shape, dim, dim
            )
        return {
            "energy": placement["energy"],
            "intake": layout.zeros(),
            "position": position,
            "velocity": torch.zeros_like(position),
            "basis": basis,
            "radius": layout.full(self.radius),
            "material": self.material.expand(*layout.shape, -1),
        }

    def forward(self, body, actions, genes, rng):
        opening = actions["open"].clamp(0.0, 1.0)
        return {
            "demand": self.uptake * opening,
            "cost": self.maintenance + self.aperture_cost * opening.square(),
            "basis": body["basis"],
            "velocity": torch.zeros_like(body["velocity"]),
        }


class Thruster(Anchor):
    """Combine local motor outputs into bounded acceleration in any dimension."""

    def __init__(
        self, directions: torch.Tensor, *, speed=0.075, drag=0.55, work=0.005, **kwargs
    ):
        super().__init__(**kwargs)
        if not 0 < drag <= 1 or min(speed, work) < 0:
            raise ValueError("Invalid motor specification")
        self.register_buffer("directions", directions)
        self.speed = speed
        self.drag = drag
        self.work = work

    def drive(self, body, command):
        magnitude = command.norm(dim=-1, keepdim=True).clamp_min(1.0)
        return body["basis"], (command / magnitude).unsqueeze(-2) @ body["basis"]

    def forward(self, body, actions, genes, rng):
        result = super().forward(body, actions, genes, rng)
        command = actions["ports"] @ self.directions
        basis, thrust = self.drive(body, command)
        if isinstance(genes.get("power"), torch.Tensor) and genes[
            "power"
        ].shape != body["energy"].shape + (1,):
            raise ValueError("Power traits require shape (1,)")
        effort = thrust.squeeze(-2) * genes.get("power", 1.0)
        result["velocity"] = (1 - self.drag) * body[
            "velocity"
        ] + self.drag * self.speed * effort
        result["basis"] = basis
        result["cost"] = result["cost"] + self.work * effort.square().sum(-1)
        return result


class Rotor(Thruster):
    """A nonholonomic 2D body with turning and forward thrust only."""

    def __init__(self, directions: torch.Tensor, *, turn_limit=0.38, **kwargs):
        super().__init__(directions, **kwargs)
        if directions.shape[1] != 2 or turn_limit <= 0:
            raise ValueError("Rotor requires planar directions and positive turn limit")
        self.turn_limit = turn_limit

    def drive(self, body, command):
        direction = normalize(command)
        turn = torch.atan2(direction[..., 1], direction[..., 0]).clamp(
            -self.turn_limit, self.turn_limit
        )
        basis = frame2d(turn) @ body["basis"]
        magnitude = command.norm(dim=-1, keepdim=True).clamp(max=1.0)
        thrust = basis[..., :1, :] * magnitude.unsqueeze(-1)
        return basis, thrust
