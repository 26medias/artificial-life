"""Contrast two matched presentations with independently replayable module outputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from torch import Tensor

from alife.analysis.interventions import Response


@dataclass(frozen=True)
class Effects:
    """Signed changes retain all original dimensions and can cancel."""

    total: Tensor
    replay: Tensor
    presentation: Tensor


def effects(aa: Tensor, ab: Tensor, ba: Tensor, bb: Tensor) -> Effects:
    """First index is the presentation, second the source of the other signal.

    Average the effect of changing each factor across both settings of the
    other. The sum is exactly the change between the two matched corners.
    """
    if not aa.is_floating_point() or any(
        x.shape != aa.shape or x.dtype != aa.dtype or x.device != aa.device
        for x in (ab, ba, bb)
    ):
        raise ValueError("Use matched floating point measurements in all four cells")
    return Effects(aa - bb, ((aa - ab) + (ba - bb)) / 2, ((aa - ba) + (ab - bb)) / 2)


def tape(rows: Mapping[object, Response], order, channels):
    """Play a named sequence through intercept(), including any branch points.

    The caller supplies one key per invocation. A fork can reuse a common
    prefix and then replay different interventions for several test inputs.
    """
    names, keys = tuple(channels), tuple(order)
    if not keys or not names or len(set(names)) != len(names):
        raise ValueError("Specify replay order and distinct named outputs")
    if any(k not in rows or not set(names).issubset(rows[k]) for k in keys):
        raise ValueError("A replay source is missing a requested output")

    def play(t: int, values: Response):
        if not 0 <= t < len(keys):
            raise ValueError("No response at this step")
        return {k: rows[keys[t]][k] for k in names}

    return play


def policy_difference(delta: Tensor, directions: Tensor):
    """Measure a signed probability change over rest and projected actions.

    The first action is rest. Directions contain each other action's
    projection on a reference axis. For two normalized distributions the
    half L1 norm is total variation. An interaction may be as large as two.
    """
    if (
        delta.ndim < 1
        or delta.shape[-1] < 2
        or delta[..., 1:].shape != directions.shape
        or delta.device != directions.device
        or not delta.is_floating_point()
        or not directions.is_floating_point()
    ):
        raise ValueError("Project each non-rest motor onto a common axis")
    return {
        "magnitude": delta.abs().sum(-1) * 0.5,
        "active": -delta[..., 0],
        "toward": (delta[..., 1:] * directions).sum(-1),
    }
