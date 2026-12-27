"""Inspection outside the policy boundary. Intended for selected lives, not training."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TextIO

import torch

from .state import State, Step


@dataclass(frozen=True)
class Life:
    """Stable identity within a simulation, including its independent world."""

    group: str
    world: int
    uid: int

    def __post_init__(self):
        if self.uid < 0 or self.world < 0:
            raise ValueError("A life needs a nonnegative world and uid")


DEFAULT_FIELDS = ("body", "observations", "actions", "signals", "events")
EXTRA_FIELDS = ("genes", "memory", "intents")


def inspect_life(
    identity: Life, before: State, step: Step, *, fields=DEFAULT_FIELDS
) -> dict | None:
    """Read pre-action state and realized transitions for an individual.

    Returns None before birth or after death. The last record belongs to
    the dying organism even if a newborn immediately occupies the same slot.
    Selected tensors move to CPU, synchronizing the device for inspection.
    """
    if not set(fields) <= set(DEFAULT_FIELDS + EXTRA_FIELDS):
        raise KeyError("Trace requests an unknown group of channels")
    key, w = identity.group, identity.world
    if before.seed != step.state.seed or before.tick + 1 != step.state.tick:
        raise ValueError("Trace requires the state preceding the supplied step")
    group = before.groups[key]
    record = step.records[key]
    if not torch.equal(group.uid[w], record.uid[w]):
        raise ValueError("Trace occupant mismatch")
    found = (record.uid[w] == identity.uid).nonzero(as_tuple=True)[0]
    if not len(found):
        return None
    if len(found) != 1:
        raise ValueError("Duplicate individual identity")
    i = found.item()
    data = {
        **asdict(identity),
        "tick": before.tick,
        "parent": group.parent[w, i].item(),
        "generation": group.generation[w, i].item(),
        "age": group.age[w, i].item(),
        "died": record.died[w, i].item(),
        "children": [],
    }
    if record.reproduced[w, i]:
        after = step.state.groups[key]
        born = record.newborn[w] & (after.parent[w] == identity.uid)
        data["children"] = after.uid[w, born].tolist()
    for k in fields:
        source = group if k in {"memory", "body", "genes"} else record
        data[k] = {
            name: vector[w, i].detach().tolist()
            for name, vector in getattr(source, k).items()
        }
    return data


def write_life(
    file: TextIO, identity: Life, before: State, step: Step, *, fields=DEFAULT_FIELDS
) -> bool:
    """Append a JSON line if this life was present on the tick."""
    data = inspect_life(identity, before, step, fields=fields)
    if data is None:
        return False
    file.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    return True
