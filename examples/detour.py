"""Drive a ground animal with the shared Engine and interrupt one reading."""

import math

import torch

from alife.experiments.archive import load
from alife.experiments.detours import ROOT, path
from alife.experiments.evaluate_detours import field
from alife.habitats.detour import DEFAULT, build


def walk(seed=350102, layout="pocket", i=18):
    # Supply your own start, rectangular solids, emitters and edible locations
    # in place of this archived test field. One walker per independent world.
    world = {k: x[i : i + 1] for k, x in field(layout).items()}
    weights = load(path(ROOT, seed, "mixed"))["weights"]
    brain = torch.tensor(weights, dtype=torch.float64)
    engine = build(world, brain, 120).double()
    state = engine.start()
    alternate = build(world, brain, 120, mode="no_touch").double()
    touch = None
    for step in range(1, 121):
        move = engine(state)
        r = move.records["walker"]
        if touch is None and r.observations["readings"][0, 0, 3:5].any():
            # Same body and recurrent state for this one step. Continue with
            # the original action even when the alternative disagrees.
            other = alternate(state).records["walker"]

            def angle(record):
                return math.degrees(DEFAULT.turn * record.actions["turn"].item())

            touch = (step, angle(r), angle(other))
        state = move.state
        if r.events["ate"].item():
            return step, touch
        if r.died.item():
            break
    return 0, touch


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, number in (("Bean", 350102), ("Fig", 350101)):
        for shape in ("pocket", "lower"):
            arrival, first = walk(number, shape)
            result = f"meal on step {arrival}" if arrival else "no meal"
            at, actual, changed = first
            print(
                f"{name}, {shape} → {result}. First contact on step {at}, "
                f"{actual:+.1f}° vs {changed:+.1f}° without touch."
            )
