"""Continuous contact navigation with a noisy local field and fixed motor wiring."""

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
)
from alife.habitats.routes import GROUP
from alife.spatial import Box, Grid, entry_time

SCALE = 1 << 16


@dataclass(frozen=True)
class Terrain:
    shape: tuple[int, ...]
    step: float = 0.75
    radius: float = 0.5
    jitter: float = 1 / 16
    noise: float = 0.035
    maintenance: float = 1 / 16

    def __post_init__(self):
        if (
            len(self.shape) not in (2, 3)
            or any(type(n) is not int or not 3 <= n <= 64 for n in self.shape)
            or not 0 < self.step <= 1
            or not 0 < self.radius <= 0.5
            or not 0 <= self.maintenance <= 1
            or not 0 <= self.jitter <= 0.5
            or not math.isfinite(self.noise)
            or self.noise < 0
            or self.step
            + math.sqrt(len(self.shape)) * (self.jitter + 1 / SCALE)
            + self.radius
            >= min(self.shape) / 2
        ):
            raise ValueError(
                "Use a local movement with at most one relevant periodic image"
            )
        if self.jitter * SCALE != int(self.jitter * SCALE):
            raise ValueError("Execution noise must span whole coordinate increments")

    @property
    def grid(self):
        return Grid(Box(self.shape, periodic=True), self.shape)

    @property
    def actions(self):
        return 2 * len(self.shape)


SPACES = {"plane": Terrain((5, 5)), "volume": Terrain((3, 3, 3))}


def snap(x):
    """One binary scale throughout. Cell centers do not constrain movement."""
    return (x * SCALE).floor() / SCALE


class LocalMixture(Sensor):
    def __init__(self, terrain, *, motion_noise=None):
        super().__init__()
        if motion_noise is not None and (
            not math.isfinite(motion_noise) or motion_noise < 0
        ):
            raise ValueError("Use a finite motion error scale")
        self.motion_noise = motion_noise
        self.grid = terrain.grid
        self.noise = terrain.noise

    def forward(self, state, group, rng):
        body = state.groups[group].body
        p = body["position"]
        offset = rng.fork("offset").uniform(
            *p.shape, dtype=p.dtype
        ) * self.grid.box.size(p)
        point = self.grid.box.move(p, state.fields["translated"] * offset)[0]
        reading = self.grid.sample(state.fields["material"], point)
        noise = rng.normal(*reading.shape, dtype=reading.dtype)
        reading = {
            "texture": reading + self.noise * noise,
            "intake": body["intake"],
            "internal": body["stores"],
        }
        if self.motion_noise is not None:
            motion = body["last_motion"]
            error = rng.fork("motion_error").normal(*motion.shape, dtype=motion.dtype)
            reading["motion"] = torch.where(
                body["moved"].unsqueeze(-1),
                motion + self.motion_noise * error,
                0.0,
            )
        return reading


class CalibratedMotion(Body):
    def forward(self, body, actions, genes, rng):
        axis = body["motor_vectors"]
        index = actions["motor"][..., None, None].expand(
            *axis.shape[:-2], 1, axis.shape[-1]
        )
        return {"motion": axis.gather(-2, index).squeeze(-2)}


class Sources(Habitat):
    """Enter a finite radius to absorb a nutrient. Staying inside gives no new intake."""

    def __init__(self, terrain, mixture, *, disturbed, translated, track_motion=False):
        super().__init__()
        if (
            mixture.ndim != 2
            or min(mixture.shape) < 1
            or not mixture.isfinite().all()
            or not mixture.is_floating_point()
        ):
            raise ValueError("Supply a finite sensor mixing matrix")
        self.terrain = terrain
        self.box = terrain.grid.box
        self.disturbed = disturbed
        self.translated = translated
        self.track_motion = track_motion
        self.register_buffer("mixture", mixture.detach().clone())
        self.register_buffer(
            "radius", torch.tensor(terrain.radius, dtype=torch.float64)
        )

    def start(self, layouts, rng):
        layout = layouts[GROUP]
        w = layout.worlds
        d = self.box.dim

        def uniform(name, *dims):
            return rng.fork(name).uniform(*dims, dtype=layout.dtype)

        edge = self.box.size(self.mixture)
        material = (
            2 * uniform("material", w, *self.terrain.shape, self.mixture.shape[-1]) - 1
        )
        first = snap(uniform("source", w, d) * edge)
        dim = uniform("offset_axis", w, d).argmax(-1)
        axis = torch.arange(d, device=layout.device) == dim[:, None]
        offset = uniform("separation", w, d) - 0.5 + axis * edge * 0.5
        second = self.box.move(first, snap(offset))[0]
        centers = torch.stack((first, second), dim=1)
        # QR of an isotropic matrix gives perpendicular axes. Both signs
        # enter the same random permutation of motor wiring.
        rotation, _ = torch.linalg.qr(
            rng.fork("orientation").normal(*layout.shape, d, d, dtype=layout.dtype)
        )
        steps = (rotation * self.terrain.step * SCALE).round() / SCALE
        vectors = torch.cat((steps, -steps), -2)
        order = uniform("motors", *layout.shape, d * 2).argsort(-1)
        fields = {
            "sources": centers,
            "material": material @ self.mixture.T,
            "disturbed": layout.full(self.disturbed, 1, dtype=torch.bool),
            "translated": layout.full(self.translated, 1, dtype=torch.bool),
        }
        body = {
            "position": snap(uniform("position", *layout.shape, d) * edge),
            "intake": layout.zeros(2),
            "stores": layout.full(1.0, 2),
            "motor_vectors": vectors.gather(-2, order.unsqueeze(-1).expand_as(vectors)),
        }
        if self.track_motion:
            body.update(
                last_motion=layout.zeros(d), moved=layout.zeros(dtype=torch.bool)
            )
        return Initial(fields, {GROUP: Founders(layout.founders(), body)})

    def supply(self, state, origin, move, position, entered):
        """Resolve which geometric entries deliver intake and update the field."""
        return state.fields, entered

    def forward(self, state, intents, rng):
        pop = state.groups[GROUP]
        body = pop.body
        origin = body["position"]
        z = rng.fork("disturbance").uniform(*origin.shape, dtype=origin.dtype)
        gust = snap((2 * z - 1) * self.terrain.jitter) * state.fields["disturbed"]
        move = intents[GROUP]["motion"] + gust
        position = self.box.move(origin, move)[0]
        separation = (
            origin.unsqueeze(-2) - state.fields["sources"].unsqueeze(1)
        ).double()
        times = entry_time(
            self.box, separation, move.unsqueeze(-2).double(), self.radius
        )
        entered = times.isfinite() & (times > 0)
        fields, supplied = self.supply(state, origin, move, position, entered)
        intake = supplied.to(origin.dtype)
        stores = (
            (body["stores"] - self.terrain.maintenance).clamp_min(0) + intake
        ).clamp_max(1)
        next_body = {**body, "position": position, "stores": stores, "intake": intake}
        if self.track_motion:
            next_body.update(last_motion=move, moved=pop.alive)
        events = {
            "absorbed": intake,
            "stores": stores,
            "displacement": move,
            "disturbance": gust,
        }
        return Resolution(fields, {GROUP: Outcome(next_body, pop.alive, events=events)})


def build(
    terrain,
    mixture,
    brain,
    *,
    disturbed=True,
    translated=False,
    slots=1,
    debug=False,
    motion_noise=None,
):
    field = Sources(
        terrain,
        mixture,
        disturbed=disturbed,
        translated=translated,
        track_motion=motion_noise is not None,
    )
    return assemble(field, brain, slots, motion_noise, debug)


def assemble(field, brain, slots, motion_noise, debug=False):
    body = Organism(
        slots,
        LocalMixture(field.terrain, motion_noise=motion_noise),
        brain,
        CalibratedMotion(),
    )
    return Engine(field, {GROUP: body}, debug=debug)
