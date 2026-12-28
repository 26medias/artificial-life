"""Replicated population search over a shared parameter buffer."""

from __future__ import annotations

from time import monotonic

import torch

from alife.core import RandomStream
from alife.learning.evolution import Distribution


@torch.inference_mode()
def select_weights(weights, evaluate, search, seed, key, *, every=10):
    """Refill weights in place so captured and eager worlds see the same candidates.

    evaluate(world_seed, steps) returns one score per world, with the
    replicates of each candidate adjacent. Replicate draws and the meaning
    of a score belong to the specific experiment.
    """
    if (
        weights.ndim != 2
        or weights.shape[0] != search.candidates
        or weights.dtype != torch.float32
        or every < 1
        or search.generations > 10000
    ):
        raise ValueError(
            "Use one float32 network per candidate and at most 10,000 generations"
        )
    device = weights.device
    dist = Distribution.start(weights.shape[1], search.spread, device)
    trace = []
    start = monotonic()
    for step in range(search.generations):
        rng = RandomStream(seed, device, "search", str(step))
        weights.copy_(dist.sample(search.candidates, rng.fork("mutation")))
        x = evaluate(10000 * seed + step, search.steps)
        if x.shape != (search.candidates * search.replicates,):
            raise ValueError("Expected one score per world in candidate order")
        fitness = x.reshape(search.candidates, search.replicates).mean(-1)
        dist = dist.select(
            weights, fitness, search.elite, rate=search.rate, floor=search.floor
        )
        trace.append(
            torch.stack(
                [fitness.mean(), fitness.max(), fitness.std(), dist.scale.mean()]
            )
        )
        if (step + 1) % every == 0 or step + 1 == search.generations:
            print(
                seed,
                key,
                step + 1,
                *(round(v, 5) for v in trace[-1].tolist()),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    return {
        "weights": dist.center.tolist(),
        "scale": dist.scale.tolist(),
        "trace": torch.stack(trace).tolist(),
    }
