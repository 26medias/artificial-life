"""Prepare fixed batches of stochastic world steps for recurrent training.

Draw one tensor per named request with time on the leading axis. The usual
simulation draws each tick separately. This is another reproducible sampling
law with the same distributions, suitable for updating a captured CUDA graph.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from alife.core import Engine, RandomStream, State


class _Slice(RandomStream):
    def __init__(self, table, tick, path=()):
        self.table, self.tick = table, tick
        self.device = table.device
        self.path, self.index = path, 0

    def fork(self, name):
        return _Slice(self.table, self.tick, (*self.path, name))

    @property
    def generator(self):
        raise TypeError("Use named uniform or normal draws in a prepared rollout")

    def uniform(self, *shape, dtype=torch.float32):
        return self._draw("uniform", shape, dtype)

    def normal(self, *shape, dtype=torch.float32):
        return self._draw("normal", shape, dtype)

    def _draw(self, law, shape, dtype):
        key = (self.path, self.index)
        self.index += 1
        request = (law, shape, dtype)
        if key not in self.table.signature:
            if self.table.sealed:
                raise ValueError(f"Unexpected random request for {key}")
            self.table.add(key, request)
        if self.table.signature[key] != request:
            raise ValueError(f"A draw changed distribution, shape or type for {key}")
        return self.table.series[key][self.tick]


class DrawTable:
    """A repeated fork restarts its sequence, including matched choices by twins."""

    def __init__(self, steps, device, seed, signature=None):
        if type(steps) is not int or steps < 1:
            raise ValueError("A rollout must last at least one tick")
        self.steps = steps
        self.device = torch.device(device)
        self.sealed = signature is not None
        self.signature = {}
        self.series = {}
        self.seed = seed
        for key, request in (signature or {}).items():
            self.add(key, request)

    def add(self, key, request):
        law, shape, dtype = request
        if law not in ("uniform", "normal"):
            raise ValueError("Unsupported draw type")
        stream = RandomStream(self.seed, self.device, "window", repr(key))
        self.series[key] = getattr(stream, law)(self.steps, *shape, dtype=dtype)
        self.signature[key] = request

    def at(self, tick):
        if not 0 <= tick < self.steps:
            raise ValueError("No prepared draws at that tick")
        return _Slice(self, tick)

    def copy_to(self, device):
        """Copy realized draws. Reusing only the seed can change every draw."""
        if not self.sealed:
            raise ValueError("Prepare a complete draw table before copying it")
        target = torch.empty(0, device=device).device
        copy = DrawTable(self.steps, target, self.seed)
        copy.signature = dict(self.signature)
        copy.series = {
            k: x.to(device=target, copy=True) for k, x in self.series.items()
        }
        copy.sealed = True
        return copy

    def copy_(self, other):
        if (
            not self.sealed
            or not other.sealed
            or self.signature != other.signature
            or self.steps != other.steps
            or self.device != other.device
        ):
            raise ValueError("Prepared draws must use the same rollout layout")
        self.seed = other.seed
        for k, v in self.series.items():
            v.copy_(other.series[k])


@dataclass
class Start:
    """A detached world with storage stable across graph replays."""

    state: State

    @torch.no_grad()
    def copy_(self, other):
        def copy(a, b):
            if isinstance(a, dict):
                if a.keys() != b.keys():
                    raise ValueError("World channels changed between batches")
                for k, v in a.items():
                    copy(v, b[k])
            elif isinstance(a, torch.Tensor):
                if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
                    raise ValueError("World tensor layout changed between batches")
                a.copy_(b)
            elif a != b:
                raise ValueError("Rollout metadata changed")

        copy(self.state.tensors(), other.state.tensors())


class Windows:
    """Independent starts and fresh draw tables for an engine with fixed shapes.

    A dry rollout discovers each named random request. Components must be
    functional with repeatable draw shapes, including when slots are vacant.
    The start seed is consumed by engine.start, then the step streams replace
    its role. Scalar Python metadata stays fixed during graph replay.
    """

    @torch.no_grad()
    def __init__(self, engine: Engine, worlds: int, steps: int, seed: int):
        if worlds < 1:
            raise ValueError("Supply at least one world")
        self.engine = engine
        self.worlds = worlds
        self.steps = steps
        self.seed = seed
        state = engine.start(worlds, seed=self._seed(-1))
        draws = DrawTable(steps, state.device, self._seed(-1))
        for t in range(steps):
            state = engine(state, stream=draws.at(t)).state
        self.signature = draws.signature

    def _seed(self, i):
        # Separate complete training schedules even when fit seeds are adjacent.
        return (self.seed << 32) + (i + 1)

    @torch.no_grad()
    def __call__(self, index):
        if type(index) is not int or not 0 <= index < 2**32 - 1:
            raise ValueError("Use a nonnegative training batch index below 2**32-1")
        seed = self._seed(index)
        initial = self.engine.start(self.worlds, seed=seed)
        start = Start(replace(initial.clone(), seed=0))
        draws = DrawTable(self.steps, initial.device, seed, self.signature)
        return start, draws
