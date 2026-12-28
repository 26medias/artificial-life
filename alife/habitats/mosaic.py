"""Persistent spatial textures, shared stores and outcome-dependent physiology."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from alife.core import Sensor
from alife.spatial import Grid
from alife.spatial.sensors import basis

from .continuous import Anchor, Landscape
from .resource import Assimilation, Budget


class Mosaic(Landscape):
    """Balanced material types in a persistent spatial field.

    Sampling depletes a cell whether or not an individual can extract energy.
    Other bodies can deplete the same store before it recovers. The private
    effect field is never supplied to the texture receptor.
    """

    def __init__(
        self,
        grid: Grid,
        founders: dict[str, int],
        budget: Budget,
        *,
        types: int = 6,
        features: int = 6,
        reversal: int | None = None,
        **kwargs,
    ):
        super().__init__(grid, founders, budget, **kwargs)
        if types < 2 or types % 2 or features < 1:
            raise ValueError(
                "Specify an even number of materials and positive feature count"
            )
        if reversal is not None and reversal < 1:
            raise ValueError("Reversal interval must be positive")
        if self.stock < 0:
            raise ValueError("Stock must be nonnegative")
        self.types, self.features = types, features
        self.reversal = reversal

    def initialize(self, layout, rng):
        n = layout.worlds
        m = self.types
        f = self.features
        shape = self.grid.shape

        def uniform(key, *size):
            return rng.fork(key).uniform(*size, dtype=layout.dtype)

        cell = (uniform("locations", n, math.prod(shape)) * m).long().clamp_max(m - 1)
        signatures = 2 * uniform("material", n, m, f) - 1
        texture = signatures.gather(1, cell[..., None].expand(-1, -1, f))
        assigned = uniform("effect", n, m).argsort(-1) < m // 2
        edible = assigned.gather(1, cell).to(layout.dtype)
        capacity = torch.full(
            (n, *shape, 1), self.stock, device=layout.device, dtype=layout.dtype
        )
        return {
            "texture": texture.reshape(n, *shape, f),
            "yield": edible.reshape(n, *shape, 1),
            "ceiling": capacity,
            "stock": capacity.clone(),
        }

    def travel(self, fields, body, intent):
        position, velocity = self.grid.box.move(body["position"], intent["velocity"])
        contact, _ = self.grid.box.move(body["position"], intent["sample_delta"])
        return {"position": position, "velocity": velocity, "contact": contact}

    def distribute(self, stock, moved, demand, keys):
        points = {k: {"position": moved[k]["contact"]} for k in keys}
        return super().distribute(stock, points, demand, keys)

    def assimilate(self, state, key, moved, amount, intent):
        yield_fraction = self.grid.sample(
            state.fields["yield"], moved["contact"], linear=False
        ).squeeze(-1)
        if self.reversal is not None and (state.tick // self.reversal) % 2:
            yield_fraction = 1 - yield_fraction
        return digest(yield_fraction, amount, intent)


def digest(yield_fraction, amount, intent):
    """Convert local mass into physiological change on a grid or a graph."""
    gain = amount * yield_fraction
    damage = amount - gain
    denominator = intent["demand"].clamp_min(1e-8)
    feedback = torch.stack([gain, damage], -1) / denominator[..., None]
    return Assimilation(
        gain,
        intent["cost"] + damage,
        {"feedback": feedback},
        {"net": feedback[..., 0] - feedback[..., 1], "harm": damage, "gain": gain},
    )


def probes(body):
    return body["offsets"] @ basis(body)


class Texture(Sensor):
    """Measure every tip. Scrambling changes displayed signatures each tick."""

    def __init__(
        self, grid: Grid, *, noise=0.09, scramble=False, show_stock=False, drift=0.0
    ):
        super().__init__()
        if noise < 0:
            raise ValueError("Sensor noise cannot be negative")
        self.grid = grid
        self.noise = noise
        self.scramble = scramble
        self.show_stock = show_stock
        if not 0 <= drift <= 1:
            raise ValueError("Receptor drift must be a fraction")
        self.drift = drift

    def positions(self, body):
        """Physical probe placement depends on current body state alone."""
        alpha = body.get("drift", self.drift)
        if isinstance(alpha, Tensor):
            alpha = alpha.unsqueeze(-1)
        elif alpha == 0.0:
            return self.grid.box.move(body["position"].unsqueeze(-2), probes(body))[0]
        offsets = (1 - alpha) * probes(body) + alpha * body["velocity"].unsqueeze(-2)
        return self.grid.box.move(body["position"].unsqueeze(-2), offsets)[0]

    def forward(self, state, group, rng):
        body = state.groups[group].body
        points = self.positions(body)
        field = state.fields["texture"]
        if self.scramble:
            field = 2 * rng.fork("control").uniform(*field.shape, dtype=field.dtype) - 1
        sites = self.grid.sample(field, points, linear=False)
        if self.show_stock:
            fullness = state.fields["stock"] / state.fields["ceiling"].clamp_min(1e-8)
            sites = sites * self.grid.sample(fullness, points, linear=False)
        if self.noise:
            sites = sites + self.noise * rng.fork("measurement").normal(
                *sites.shape, dtype=sites.dtype
            )
        return {"sites": sites, "feedback": body["feedback"]}


class ContactBody(Anchor):
    """A reach, a stride, or a stride with inertial slip.

    With a fixed base only the tip moves. A free base moves the whole body,
    and samples at the landing point. Neither case implies a direction rule.
    """

    def __init__(
        self, offsets: Tensor, *, rooted=False, inertia=0.0, work=0.003, **kwargs
    ):
        super().__init__(**kwargs)
        if offsets.ndim != 2 or len(offsets) < 1 or not offsets.is_floating_point():
            raise ValueError("Offsets must be [site, dimension] floating vectors")
        if not 0 <= inertia < 1 or work < 0 or (rooted and inertia > 0):
            raise ValueError("Invalid motor specification")
        self.register_buffer("offsets", offsets)
        self.rooted = rooted
        self.inertia = inertia
        self.work = work

    def develop(self, layout, placement, genes, rng):
        body = super().develop(layout, placement, genes, rng)
        positions = body["position"]
        if positions.shape[-1] != self.offsets.shape[-1]:
            raise ValueError("Motor and environment dimensions differ")
        offsets = self.offsets.expand(*layout.shape, -1, -1)
        if "drift" in genes:
            if genes["drift"].shape != (*layout.shape, 1):
                raise ValueError("Inherited drift must be scalar with shape (1,)")
            body["drift"] = genes["drift"].clamp(0, 1)
        if "reach" in genes:
            if genes["reach"].shape != (*layout.shape, 1):
                raise ValueError("Inherited reach must be scalar with shape (1,)")
            offsets = offsets * genes["reach"].clamp_min(0).unsqueeze(-1)
        return {
            **body,
            "contact": positions,
            "feedback": layout.zeros(2),
            "offsets": offsets,
        }

    def forward(self, body, actions, genes, rng):
        index = actions["site"]
        sites = probes(body)
        tip = sites.gather(
            -2, index[..., None, None].expand(*index.shape, 1, sites.shape[-1])
        ).squeeze(-2)
        motion = (1 - self.inertia) * tip + self.inertia * body["velocity"]
        velocity = torch.zeros_like(tip) if self.rooted else motion
        distance = velocity.square().sum(-1)
        return {
            "demand": torch.full_like(distance, self.uptake),
            "cost": self.maintenance + self.work * distance,
            "velocity": velocity,
            "sample_delta": tip if self.rooted else motion,
        }
