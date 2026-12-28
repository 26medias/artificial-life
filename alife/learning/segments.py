"""Advance controlled branches of a life with common future disturbances."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.learning.windows import DrawTable, Start


def signature(engine, state):
    """Discover named requests with a dry step. Use pure, fixed-shape modules."""
    table = DrawTable(1, state.device, 0)
    with torch.inference_mode():
        engine(state, stream=table.at(0))
    return dict(table.signature)


class Segment:
    """Run a stationary engine from an arbitrary snapshot with explicit draws.

    measure(before, step) returns a fixed-size tensor. The leading time axis
    is added here. Each call returns a new state and measurements, so branches
    may share a checkpoint and the same DrawTable without overwriting it.

    Scalar seed and tick are deliberately held at zero at each step. Use
    tensor state for age, timing, or changing physics. The returned metadata
    advances from the caller's starting point. For a captured segment the
    module, layout and random request signature must remain fixed, and the
    number of steps must be divisible by the capture length.
    """

    def __init__(self, engine, measure, *, capture=0):
        if type(capture) is not int or capture < 0:
            raise ValueError("Use a nonnegative capture length")
        self.engine = engine
        self.measure = measure
        self.capture = capture
        self.graph = None

    def _step(self, state, rng):
        before = replace(state, tick=0, seed=0)
        step = self.engine(before, stream=rng)
        sample = self.measure(before, step)
        return step.state, sample

    def _chunk(self):
        state = self.start.state
        rows = []
        for i in range(self.capture):
            state, sample = self._step(state, self.draws.at(i))
            rows.append(sample)
        output = torch.stack(rows)
        # An engine can share views or constants between input and output.
        # Finish all reads before updating the input storage.
        self.start.copy_(Start(replace(state.clone(), tick=0, seed=0)))
        return output

    def _record(self, state, draws):
        self.start = Start(replace(state.clone(), seed=0, tick=0))
        self.draws = DrawTable(self.capture, state.device, 0, draws.signature)
        stream = torch.cuda.Stream(device=state.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._chunk()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.output = self._chunk()
        self.graph = graph

    @torch.inference_mode()
    def __call__(self, state, draws, steps, *, offset=None):
        offset = state.tick if offset is None else offset
        if (
            type(steps) is not int
            or steps <= 0
            or type(offset) is not int
            or offset < 0
            or offset + steps > draws.steps
            or draws.device != state.device
            or not draws.sealed
        ):
            raise ValueError(
                "Use a valid range of a prepared draw table on the state's device"
            )
        tick, seed = state.tick, state.seed
        samples = []
        if self.capture:
            if steps % self.capture or state.device.type != "cuda":
                raise ValueError("Use whole chunks on CUDA")
            if self.graph is None:
                self._record(state, draws)
            if self.draws.signature != draws.signature:
                raise ValueError("Draws no longer match the captured requests")
            self.start.copy_(Start(replace(state, seed=0, tick=0)))
            for i in range(offset, offset + steps, self.capture):
                for k, target in self.draws.series.items():
                    target.copy_(draws.series[k][i : i + self.capture])
                self.graph.replay()
                samples.append(self.output.clone())
            state = self.start.state.clone()
            trace = torch.cat(samples)
        else:
            for i in range(offset, offset + steps):
                state, sample = self._step(state, draws.at(i))
                samples.append(sample)
            trace = torch.stack(samples)
            state = state.clone()
        return replace(state, tick=tick + steps, seed=seed), trace


def paired_replay(first, second, state, end, *, block=32):
    """Advance two segments from one snapshot and one realized random stream.

    The engines may be on different devices. Generate the draws with the
    first segment, then copy them to the second. Preserve the same block
    offsets as trace_blocks. Each segment receives independent storage.
    """
    if block < 1 or end <= state.tick or (end - state.tick) % block:
        raise ValueError("Align the end of the replay with the draw blocks")
    target = next(iter(second.engine.layouts(state.worlds).values())).device
    other = state.copy_to(target)
    requests = signature(first.engine, state)
    if signature(second.engine, other) != requests:
        raise ValueError("Both segments must make the same random requests")
    while state.tick < end:
        draws = DrawTable(
            block, state.device, (state.seed << 32) + state.tick, requests
        )
        state, a = first(state, draws, block, offset=0)
        other, b = second(other, draws.copy_to(target), block, offset=0)
        yield (state, a), (other, b)


def trace_blocks(sim, state, end, measure, *, block=32, capture=0):
    """Yield each state and within-block measurements on a matched stream.

    Roll out a closed history in blocks while replacing only its random draws.
    The named streams are keyed by the initial seed and the absolute block
    start. Supply a stationary engine, as required by Segment.
    """
    if (
        end <= state.tick
        or block < 1
        or (end - state.tick) % block
        or capture
        and block % capture
    ):
        raise ValueError(
            "Align increasing checkpoints, random blocks and capture length"
        )
    requests = signature(sim, state)
    segment = Segment(sim, measure, capture=capture)
    while state.tick < end:
        draws = DrawTable(
            block, state.device, (state.seed << 32) + state.tick, requests
        )
        state, trace = segment(state, draws, block, offset=0)
        yield state, trace


def rollout(sim, state, schedule, measure, *, block=32, capture=0):
    """Yield a state and cumulative world-level measurements at each checkpoint."""
    if (
        not schedule
        or schedule[0] <= state.tick
        or tuple(sorted(set(schedule))) != tuple(schedule)
        or block < 1
        or any((t - state.tick) % block for t in schedule)
    ):
        raise ValueError("Align increasing checkpoints and random blocks")
    totals = None
    for after, trace in trace_blocks(
        sim, state, schedule[-1], measure, block=block, capture=capture
    ):
        part = trace.sum(0, dtype=torch.float64)
        totals = part if totals is None else totals + part
        if after.tick in schedule:
            yield after, totals
