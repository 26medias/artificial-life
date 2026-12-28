"""Physical receptors for states whose bodies implement spatial conventions."""

from __future__ import annotations

import torch
from torch import Tensor

from alife.core import Sensor, State

from .fields import Grid
from .geometry import Box, Surfaces, cast, frame2d


def basis(body):
    if "basis" in body:
        return body["basis"]
    if "heading" in body:
        return frame2d(body["heading"])
    position = body["position"]
    d = position.shape[-1]
    return torch.eye(d, device=position.device, dtype=position.dtype).expand(
        *position.shape[:2], d, d
    )


def survey(state: State, group: str) -> tuple[Surfaces, Tensor]:
    """Present every embodied population and any static surface field.

    The adapter uses geometry and continuous material features. An individual
    with zero radius is transparent. The exclusion index stays inside cast.
    """
    items = []
    offset = 0
    index = None
    for name, p in state.groups.items():
        b = p.body
        if name == group:
            index = offset + torch.arange(
                p.uid.shape[1], device=p.uid.device
            ).expand_as(p.uid)
        items.append(
            Surfaces(
                b["position"],
                b["velocity"],
                b["radius"],
                b["material"],
                p.alive & (b["radius"] > 0),
            )
        )
        offset += p.uid.shape[1]
    if "surfaces.position" in state.fields:
        items.append(
            Surfaces(
                *(state.fields["surfaces." + k] for k in Surfaces.__dataclass_fields__)
            )
        )
    if index is None:
        raise KeyError(group)
    return Surfaces.join(*items), index


class Panorama(Sensor):
    """Return a complete egocentric image before any attention step.

    Material and velocity are resolved per nearest visible surface. Empty and
    occluded rays cannot carry a hidden object's velocity, index or role.
    """

    def __init__(
        self,
        box: Box,
        directions: Tensor,
        reach: float | str,
        *,
        wall: Tensor | None = None,
        chunk: int | None = None,
    ):
        super().__init__()
        if directions.ndim != 2 or directions.shape[-1] != box.dim:
            raise ValueError("Directions must be [rays, dimensions]")
        if not torch.allclose(
            directions.norm(dim=-1), torch.ones_like(directions[:, 0]), atol=1e-5
        ):
            raise ValueError("Ray directions must be normalized")
        if not isinstance(reach, str) and reach <= 0:
            raise ValueError("Range must be positive")
        self.register_buffer("directions", directions)
        self.register_buffer("wall", wall)
        self.reach = reach
        self.box = box
        self.chunk = chunk

    def surfaces(self, state, group, rng):
        """Override in a receptor to change optical properties before casting."""
        return survey(state, group)

    def availability(self, state, group, objects):
        """Optional per-observer visibility before occlusion."""
        return None

    def forward(self, state, group, rng):
        b = state.groups[group].body
        reach = (
            b[self.reach].clamp_min(1e-6)
            if isinstance(self.reach, str)
            else torch.full_like(b["radius"], self.reach)
        )
        objects, exclude = self.surfaces(state, group, rng)
        orientation = basis(b)
        image = cast(
            self.box,
            objects,
            b["position"],
            b["velocity"],
            orientation,
            self.directions,
            reach,
            exclude=exclude,
            available=self.availability(state, group, objects),
            boundary=self.wall,
            chunk=self.chunk,
        )
        presence = image.present
        return {
            "proximity": 1 - image.distance / reach[..., None],
            "present": presence,
            "material": image.material,
            "motion": image.motion,
            "touch": presence & (image.distance <= b["radius"][..., None]),
        }


class Receptors(Sensor):
    """Body-relative sampling sites for arbitrary spatial fields."""

    def __init__(self, grid: Grid, field: str, offsets: Tensor, *, linear: bool = True):
        super().__init__()
        self.grid = grid
        self.field = field
        self.linear = linear
        if offsets.ndim != 2 or offsets.shape[-1] != grid.box.dim:
            raise ValueError("Offsets must have one row per sampling site")
        self.register_buffer("offsets", offsets)

    def forward(self, state, group, rng):
        body = state.groups[group].body
        points = body["position"].unsqueeze(-2) + self.offsets @ basis(body)
        return {
            "samples": self.grid.sample(
                state.fields[self.field], points, linear=self.linear
            )
        }


class Internal(Sensor):
    """Explicitly expose local bodily channels. Absolute location is opt-in."""

    def __init__(self, *names: str):
        super().__init__()
        self.names = names

    def forward(self, state, group, rng):
        body = state.groups[group].body
        return {key: body[key] for key in self.names}
