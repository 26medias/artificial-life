"""Counterfactual views for the experimenter. No writes to a live world."""

from __future__ import annotations

import torch
from torch import Tensor

from alife.core import State
from alife.spatial import Surfaces, cast
from alife.spatial.sensors import Panorama, basis


def recast_material(
    eye: Panorama,
    state: State,
    group: str,
    *,
    target: Tensor | None = None,
    location: Tensor | None = None,
):
    """Recast an earlier spectrum, optionally moving one surface per observer.

    For each observer, target is an index into the *sensor's* scene. Use -1 to
    preserve that view. The observer stays put and self-exclusion still applies.
    This works with deterministic panoramic geometry, before any optical noise
    or postprocessing. No change to an object's velocity is implied or read out.
    """
    body = state.groups[group].body
    scene, exclude = eye.surfaces(state, group, None)
    position = body["position"]
    worlds, slots, dim = position.shape
    if (target is None) != (location is None):
        raise ValueError("Supply both target and replacement position")
    if target is not None and (
        target.shape != (worlds, slots) or location.shape != position.shape
    ):
        raise ValueError("Expected one optional repositioning per observer")

    def copies(x):
        return x.unsqueeze(1).expand(-1, slots, *x.shape[1:]).flatten(0, 1)

    surfaces = {k: copies(getattr(scene, k)) for k in Surfaces.__dataclass_fields__}
    if target is not None:
        indices = torch.arange(scene.position.shape[1], device=position.device)
        changed = (target.reshape(-1, 1) == indices).unsqueeze(-1)
        surfaces["position"] = torch.where(
            changed, location.reshape(-1, 1, dim), surfaces["position"]
        )
    reach = (
        body[eye.reach].clamp_min(1e-6)
        if isinstance(eye.reach, str)
        else torch.full_like(body["radius"], eye.reach)
    )
    result = cast(
        eye.box,
        Surfaces(**surfaces),
        position.reshape(-1, 1, dim),
        body["velocity"].reshape(-1, 1, dim),
        basis(body).reshape(-1, 1, dim, dim),
        eye.directions,
        reach.reshape(-1, 1),
        exclude=exclude.reshape(-1, 1),
        boundary=eye.wall,
    )
    return result.material.reshape(worlds, slots, *result.material.shape[-2:])
