"""Copy a foraging body and remove one private preference, keeping its routes."""

from __future__ import annotations

import argparse

import torch

from alife.analysis.sustenance import GROUP, LEVELS, erase
from alife.habitats.routes import SPACES, build
from alife.learning.branches import PairedSegment, stack_worlds
from alife.learning.routes import train
from alife.neural.context import Lags, SensoryContext
from alife.neural.routes import MapSpec, RouteController
from alife.neural.sustenance import ReinforcedRoutes


def choices(model, actions, *, learn=True):
    """Three ways to recognize the same local situation."""
    memories = []
    for lag in (None, Lags((1,), ()), Lags()):
        history = SensoryContext(5, actions, lag) if lag else None
        spec = MapSpec(width=history.width if history else 5, capacity=32)
        memories.append(RouteController(model, actions, spec, context=history))
    return ReinforcedRoutes(memories, duration=6, learn=learn)


def record(before, step):
    row = step.records[GROUP]
    stores = step.state.groups[GROUP].body["stores"]
    return torch.stack(
        (row.signals["expert"], row.actions["motor"], stores.amin(-1)), -1
    ).squeeze(1)


def compare(*, space="plane", worlds=32, seed=701, textures=4):
    """Return choice probabilities at the fork and the two subsequent histories."""
    mixture, model, _ = train(seed)
    body = SPACES[space]

    def engine(learn):
        brain = choices(model, body.actions, learn=learn)
        return build(body, mixture, brain, textures=textures, maintenance=1 / LEVELS)

    # Train the sensory encoder offline. Only route records and the choice
    # rule change inside a life. Fork immediately before a fresh choice.
    learner = engine(True)
    first = learner.start(worlds, seed=seed + 1)
    practice = PairedSegment(learner, record, worlds=worlds)
    state, _ = practice(first, 192)
    weights = state.groups[GROUP].memory["choice.actor"]
    twins = stack_worlds([state, erase(state)])

    # Both copies keep updating their route records. Only preference
    # learning is now disabled, so the second actor stays at zero.
    test = PairedSegment(engine(False), record, worlds=worlds)
    _, paths = test(twins, 288)
    kept, erased = paths.split(worlds, dim=1)
    return weights.softmax(-1).squeeze(1), kept, erased


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", choices=SPACES, default="plane")
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--textures", type=int, choices=(4, 12), default=4)
    args = parser.parse_args()
    if args.worlds <= 0:
        parser.error("Use at least one world")
    torch.set_num_threads(1)
    probability, kept, erased = compare(**vars(args))
    print("Choice probabilities after 192 moves in world 0")
    print("                      Current   Reading   Arrival")
    for name, values in (("Keep", probability[0]), ("Erase", torch.full((3,), 1 / 3))):
        print(f"{name:<20}", *(f"{v:9.3f}" for v in values))
    print(f"Following 96 moves across {args.worlds} paired worlds")
    for i, label in enumerate(("Different memory", "Different movement")):
        print(f"{label:<23}{(kept[..., i] != erased[..., i]).float().mean():7.1%}")
    for label, trace in (("Keep", kept), ("Erase", erased)):
        print(f"{label + ' · lower store':<23}{trace[..., 2].mean():7.1%}")


if __name__ == "__main__":
    main()
