"""Data crossing the boundaries of a synchronous, batched simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from .tensors import Channels, Layout


@dataclass(frozen=True)
class Population:
    """Rows may be recycled. Only (population, world, uid) identifies a life."""

    uid: Tensor
    parent: Tensor
    generation: Tensor
    age: Tensor
    genes: Channels
    body: Channels
    memory: Channels
    next_id: Tensor

    @property
    def alive(self) -> Tensor:
        return self.uid >= 0

    @property
    def size(self) -> Tensor:
        return self.alive.sum(1)

    def layout(self, dtype: torch.dtype) -> Layout:
        return Layout(*self.uid.shape, device=self.uid.device, dtype=dtype)


@dataclass(frozen=True)
class State:
    """Complete dynamic state at a tick boundary. Treat all tensors as read-only."""

    seed: int
    tick: int
    fields: Channels
    groups: dict[str, Population]

    @property
    def device(self) -> torch.device:
        return next(iter(self.groups.values())).uid.device

    @property
    def worlds(self) -> int:
        return next(iter(self.groups.values())).uid.shape[0]

    def tensors(self, *, clone=False, cpu=False) -> dict:
        """Detach and pack only plain dictionaries, integers and tensors."""

        def cast(t):
            value = t.detach()
            if cpu:
                value = value.cpu()
            return value.clone() if clone else value

        def pack(fields):
            return {k: cast(v) for k, v in fields.items()}

        groups = {
            key: {
                k: pack(v) if isinstance(v, dict) else cast(v)
                for k, v in vars(group).items()
            }
            for key, group in self.groups.items()
        }
        return {
            "seed": self.seed,
            "tick": self.tick,
            "fields": pack(self.fields),
            "groups": groups,
        }

    @classmethod
    def from_tensors(cls, data: dict) -> State:
        return cls(
            seed=data["seed"],
            tick=data["tick"],
            fields=data["fields"],
            groups={k: Population(**v) for k, v in data["groups"].items()},
        )

    def copy_to(self, device) -> State:
        """Fork a snapshot on another device, preserving the realized world.

        This copies detached tensors even for the same device. The model
        and future random draws are separate from the snapshot.
        """

        def transfer(value):
            if isinstance(value, dict):
                return {k: transfer(v) for k, v in value.items()}
            if isinstance(value, torch.Tensor):
                return value.to(device=device, copy=True)
            return value

        return State.from_tensors(transfer(self.tensors()))

    def clone(self) -> State:
        """Fork all private and shared state, without retaining an autograd graph."""
        return State.from_tensors(self.tensors(clone=True))


@dataclass(frozen=True)
class Founders:
    active: Tensor
    placement: Channels = field(default_factory=dict)


@dataclass(frozen=True)
class Initial:
    fields: Channels
    groups: dict[str, Founders]


@dataclass(frozen=True)
class Decision:
    """Actions are motor requests. Memory alone persists into the next decision."""

    actions: Channels
    memory: Channels = field(default_factory=dict)
    signals: Channels = field(default_factory=dict)


@dataclass(frozen=True)
class Births:
    """At most one bid per live slot. All values are indexed by the parent.

    A bid from a parent dying on this step is legal. Only successful bids
    replace the listed parent body fields with the supplied debited values.
    """

    request: Tensor
    placement: Channels = field(default_factory=dict)
    debited: Channels = field(default_factory=dict)


@dataclass(frozen=True)
class Outcome:
    """Environment response to one population before births are settled."""

    body: Channels
    survives: Tensor
    births: Births | None = None
    events: Channels = field(default_factory=dict)


@dataclass(frozen=True)
class Resolution:
    fields: Channels
    groups: dict[str, Outcome]


@dataclass(frozen=True)
class Record:
    """Trace for the old occupants. Newborn indices refer to the next state."""

    uid: Tensor
    observations: Channels
    actions: Channels
    signals: Channels
    intents: Channels
    events: Channels
    died: Tensor
    reproduced: Tensor
    newborn: Tensor


@dataclass(frozen=True)
class Step:
    state: State
    records: dict[str, Record]
