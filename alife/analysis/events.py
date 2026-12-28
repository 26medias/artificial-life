"""Align asynchronous, individually chosen events for paired continuations."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import State, select


def _payload(state):
    tensors = state.tensors()
    return {"fields": tensors["fields"], "groups": tensors["groups"]}


def _map(tree, function):
    if isinstance(tree, dict):
        return {k: _map(v, function) for k, v in tree.items()}
    return function(tree)


def _choose(hit, current, previous=None):
    if isinstance(current, dict):
        if previous is not None and (
            not isinstance(previous, dict) or previous.keys() != current.keys()
        ):
            raise ValueError("An event channel changed between observations")
        return {
            k: _choose(hit, v, None if previous is None else previous[k])
            for k, v in current.items()
        }
    if (
        not isinstance(current, torch.Tensor)
        or current.shape[:1] != hit.shape
        or current.device != hit.device
    ):
        raise ValueError("Store batched event measurements on the simulation device")
    if previous is None:
        return current.detach().clone()
    if (
        not isinstance(previous, torch.Tensor)
        or current.shape != previous.shape
        or current.dtype != previous.dtype
    ):
        raise ValueError("An event measurement changed shape or type")
    return select(hit, current.detach(), previous)


@dataclass(frozen=True)
class EventPair:
    """World indices and original event ticks link both states to the source run."""

    worlds: torch.Tensor
    ticks: torch.Tensor
    before: State
    after: State
    measurements: dict


class FirstEvents:
    """Keep the first qualifying transition per world, in constant space.

    Measurements are observer-side tensors or nested dictionaries of tensors.
    Finishing retains only eligible rows, in source order. Pre and post states
    start a new time axis with a caller-supplied seed. Use the stored original
    inputs and intents when replaying the event itself. The common new clock
    changes future draws and may change time-dependent external physics.
    """

    def __init__(self):
        self._values = None
        self._next = None
        self._seed = None
        self.times = None

    def observe(
        self, before: State, after: State, eligible: torch.Tensor, **measurements
    ):
        if (
            after.tick != before.tick + 1
            or before.seed != after.seed
            or before.worlds != after.worlds
            or before.device != after.device
            or eligible.shape != (before.worlds,)
            or eligible.dtype != torch.bool
            or eligible.device != before.device
        ):
            raise ValueError("Supply one transition and one event flag per world")
        if self.times is None:
            self.times = torch.full_like(eligible, -1, dtype=torch.long)
            self._seed = before.seed
        elif (
            self._seed != before.seed
            or self._next != before.tick
            or self.times.shape != eligible.shape
            or self.times.device != eligible.device
        ):
            raise ValueError("Track a contiguous run with the same worlds")
        first = eligible & self.times.lt(0)
        content = {
            "before": _payload(before),
            "after": _payload(after),
            "measurements": measurements,
        }
        data = _choose(first, content, self._values)
        self._values = data
        self.times = torch.where(first, before.tick, self.times)
        self._next = after.tick

    def finish(self, *, seed: int):
        if self.times is None:
            raise ValueError("No observations yet")
        worlds = torch.nonzero(self.times >= 0).flatten()
        values = _map(self._values, lambda x: x.index_select(0, worlds))
        return EventPair(
            worlds,
            self.times[worlds],
            State.from_tensors({"seed": seed, "tick": 0, **values["before"]}),
            State.from_tensors({"seed": seed, "tick": 1, **values["after"]}),
            values["measurements"],
        )
