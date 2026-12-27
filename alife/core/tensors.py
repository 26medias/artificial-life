"""Small tensor utilities. Axes 0 and 1 always mean world and slot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import blake2b

import torch
from torch import Tensor

Channels = dict[str, Tensor]


@dataclass(frozen=True)
class Layout:
    """The allocated shape for one population across independent worlds."""

    worlds: int
    slots: int
    device: torch.device
    dtype: torch.dtype = torch.float32

    def __post_init__(self):
        if self.worlds < 1 or self.slots < 1:
            raise ValueError("World count and slot capacity must both be positive")
        if not self.dtype.is_floating_point:
            raise ValueError("The default tensor type must be floating point")

    @property
    def shape(self) -> tuple[int, int]:
        return self.worlds, self.slots

    def full(self, value, *dims: int, dtype: torch.dtype | None = None) -> Tensor:
        return torch.full(
            (*self.shape, *dims), value, device=self.device, dtype=dtype or self.dtype
        )

    def zeros(self, *dims: int, dtype: torch.dtype | None = None) -> Tensor:
        return self.full(0, *dims, dtype=dtype)

    def founders(self, count: int | None = None) -> Tensor:
        """Mark initially occupied slots, leaving space for birth."""
        n = self.slots if count is None else count
        if not 0 <= n <= self.slots:
            raise ValueError("Founder count must fit in the population")
        return (torch.arange(self.slots, device=self.device) < n).expand(self.shape)


class RandomStream:
    """Deterministic, named, time-local random streams.

    Recreating a stream with the same key restarts it. Keep one handle for
    sequential draws. A child's draws do not advance its parent's generator.
    """

    def __init__(self, seed: int, device: torch.device | str, *path: str):
        self.device = torch.device(device)
        self._seed = seed
        self._path = path
        self._generator: torch.Generator | None = None

    def fork(self, name: str) -> RandomStream:
        return RandomStream(self._seed, self.device, *self._path, name)

    @property
    def generator(self) -> torch.Generator:
        if self._generator is None:
            key = repr((self._seed, self._path)).encode("utf-8")
            value = int.from_bytes(blake2b(key, digest_size=8).digest(), "little")
            self._generator = torch.Generator(device=self.device).manual_seed(value)
        return self._generator

    def uniform(self, *shape: int, dtype: torch.dtype = torch.float32) -> Tensor:
        return torch.rand(
            shape, generator=self.generator, device=self.device, dtype=dtype
        )

    def normal(self, *shape: int, dtype: torch.dtype = torch.float32) -> Tensor:
        return torch.randn(
            shape, generator=self.generator, device=self.device, dtype=dtype
        )


def expand_to(value: Tensor, other: Tensor) -> Tensor:
    """Append singleton axes, preserving all leading batch axes."""
    return value.reshape(*value.shape, *([1] * (other.ndim - value.ndim)))


def select(mask: Tensor, yes: Tensor, no: Tensor | float = 0) -> Tensor:
    if yes.dtype == torch.bool and not isinstance(no, Tensor):
        no = bool(no)
    return torch.where(expand_to(mask, yes), yes, no)


def gather(value: Tensor, indices: Tensor) -> Tensor:
    """Read slots independently within each world, including higher rank data."""
    return value.gather(
        1, expand_to(indices, value).expand(*indices.shape, *value.shape[2:])
    )


def masked(values: Channels, valid: Tensor) -> Channels:
    return {k: select(valid, v) for k, v in values.items()}


def check_channels(
    location: str,
    values: Mapping[str, Tensor],
    layout: Layout,
    *,
    reference: Channels | None = None,
    finite: bool = False,
) -> None:
    """Check metadata without forcing GPU synchronization unless requested."""
    if reference is not None and values.keys() != reference.keys():
        raise ValueError(
            f"{location} fields changed: {list(values)} vs {list(reference)}"
        )
    for name, value in values.items():
        if not isinstance(name, str) or not isinstance(value, Tensor):
            raise TypeError(f"{location} must be a mapping from strings to tensors")
        if value.shape[:2] != layout.shape or value.device != layout.device:
            raise ValueError(
                f"{location}.{name} has shape {tuple(value.shape)} on {value.device}, "
                f"expected leading axes {layout.shape} on {layout.device}"
            )
        if reference is not None:
            old = reference[name]
            if value.shape != old.shape or value.dtype != old.dtype:
                raise ValueError(
                    f"{location}.{name} shape or dtype changed during the step"
                )
        if finite and value.is_floating_point() and not torch.isfinite(value).all():
            raise FloatingPointError(f"{location}.{name} has nonfinite values")
