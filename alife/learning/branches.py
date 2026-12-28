"""Run paired variants together without giving each a different random world."""

from __future__ import annotations

import torch

from alife.core import State
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable, Start


def stack_worlds(states):
    """Concatenate like-shaped snapshots sharing a moment and draw seed."""
    if not states or any(
        (s.seed, s.tick, s.worlds, s.device)
        != (states[0].seed, states[0].tick, states[0].worlds, states[0].device)
        for s in states
    ):
        raise ValueError("Branches must share seed, moment, layout and device")

    def join(rows):
        a = rows[0]
        if isinstance(a, dict):
            if any(not isinstance(x, dict) or x.keys() != a.keys() for x in rows):
                raise ValueError("Branches must share channels")
            return {k: join([x[k] for x in rows]) for k in a}
        if isinstance(a, torch.Tensor):
            if (
                any(x.dtype != a.dtype or x.shape != a.shape for x in rows)
                or a.shape[0] != states[0].worlds
            ):
                raise ValueError("Use like-shaped tensors with a leading world axis")
            return torch.cat(rows)
        return a

    return State.from_tensors(join([s.tensors() for s in states]))


def take_worlds(state, first, count):
    """Copy a contiguous batch of worlds into independent storage."""
    if (
        any(type(v) is not int for v in (first, count))
        or first < 0
        or count < 1
        or first + count > state.worlds
    ):
        raise ValueError("Invalid branch range")

    def take(x):
        if isinstance(x, dict):
            return {k: take(v) for k, v in x.items()}
        if isinstance(x, torch.Tensor):
            return x.narrow(0, first, count).clone()
        return x

    return State.from_tensors(take(state.tensors()))


def repeat_draws(table, *, worlds, copies):
    """Replicate complete per-world disturbance histories without mutating a table."""
    if any(type(x) is not int or x < 1 for x in (worlds, copies)):
        raise ValueError("Expected positive world and branch counts")
    requests = {}
    for k, (law, shape, dtype) in table.signature.items():
        if not shape or shape[0] != worlds:
            raise ValueError("Expected a leading world axis on every random draw")
        requests[k] = (law, (worlds * copies, *shape[1:]), dtype)
    draws = DrawTable(table.steps, table.device, table.seed)
    draws.signature = requests
    draws.sealed = True
    for k, x in table.series.items():
        draws.series[k] = x.repeat(1, copies, *([1] * (x.ndim - 2)))
    return draws


class PairedWindows:
    """Train on both a fresh start and a transformed copy under identical draws.

    The transform runs outside the learning graph. It can change the distribution
    of histories. For unbiased variance reduction it must preserve the start law.
    """

    def __init__(self, windows, transform):
        self.windows = windows
        self.transform = transform

    @torch.no_grad()
    def __call__(self, index):
        start, draws = self.windows(index)
        first = start.state
        both = stack_worlds([first, self.transform(first)])
        return Start(both), repeat_draws(draws, worlds=first.worlds, copies=2)


def matched_draws(steps, device, seed, requests, *, worlds, copies):
    """Repeat the same named disturbance at corresponding worlds in each branch."""
    if any(type(x) is not int or x < 1 for x in (worlds, copies, steps)):
        raise ValueError("Expected positive batch, copy and step counts")
    single = {}
    for k, (law, shape, dtype) in requests.items():
        if not shape or shape[0] != worlds * copies:
            raise ValueError(
                "Every random stream must start with the combined world axis"
            )
        single[k] = (law, (worlds, *shape[1:]), dtype)
    return repeat_draws(
        DrawTable(steps, device, seed, single), worlds=worlds, copies=copies
    )


class PairedSegment:
    """Stationary controller and fixed number of equal, independent branches."""

    def __init__(self, engine, measure, *, worlds, block=32, capture=0):
        if (
            type(block) is not int
            or block < 1
            or type(worlds) is not int
            or worlds < 1
            or capture
            and block % capture
        ):
            raise ValueError("Use positive world and block counts with whole captures")
        self.segment = Segment(engine, measure, capture=capture)
        self.worlds = worlds
        self.block = block
        self.requests = None
        self.copies = None

    @torch.inference_mode()
    def __call__(self, state, end, *, intervene=None):
        """Optionally edit each fresh draw block outside any captured graph.

        The intervention receives the starting tick and a new DrawTable.
        All unedited draws stay paired. No intervention state is sent to
        an organism and the table's names and shapes must remain fixed.
        """
        if (
            end <= state.tick
            or end % self.block
            or state.tick % self.block
            or state.worlds % self.worlds
        ):
            raise ValueError("Expected whole world and time blocks")
        copies = state.worlds // self.worlds
        if self.requests is None:
            self.requests = signature(self.segment.engine, state)
            self.copies = copies
        elif copies != self.copies:
            raise ValueError("Branch count changed")
        history = []
        while state.tick < end:
            draws = matched_draws(
                self.block,
                state.device,
                (state.seed << 32) + state.tick,
                self.requests,
                worlds=self.worlds,
                copies=copies,
            )
            if intervene is not None:
                intervene(state.tick, draws)
            state, trace = self.segment(state, draws, self.block, offset=0)
            history.append(trace)
        return state, torch.cat(history)
