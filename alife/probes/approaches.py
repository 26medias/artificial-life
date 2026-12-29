"""Three approaches to the same two former supply sites on a plane."""

import argparse
import random
from dataclasses import replace

from alife.probes import sites as p

ROUTES = ("forward", "reverse", "side")


def variations(test, rng):
    if (
        test.dimension != 2
        or test.sites[0] != p.along(test.motors[test.guide[-1]], 2)
        or test.sites[1] != p.along(test.sites[0], -1)
    ):
        raise ValueError("Start from opposite sites on a plane")
    motors = test.motors
    f = test.guide[-1]
    back = motors.index(p.along(motors[f], -1))
    s = rng.choice([i for i in range(4) if i not in (f, back)])
    other = motors.index(p.along(motors[s], -1))
    prefix = test.guide[:-2]
    routes = {
        "forward": (back, f, f, f),
        "reverse": (f, f, f, back),
        "side": (s, f, f, other),
    }
    # All three paths have two extra steps, and every draw at a given
    # absolute tick is shared. The final movement is sensed at release.
    extra = replace(
        test,
        noise=test.noise
        + tuple(tuple(0.02 * rng.gauss(0, 1) for _ in range(2)) for _ in range(2)),
        texture=test.texture
        + tuple(tuple(0.035 * rng.gauss(0, 1) for _ in range(12)) for _ in range(2)),
        draws=test.draws
        + tuple(tuple(rng.random() for _ in range(4)) for _ in range(2)),
    )
    for route in routes.values():
        if any(sum(motors[k][j] for k in route) != test.sites[0][j] for j in (0, 1)):
            raise ValueError("Changed release location")
    return {key: replace(extra, guide=prefix + steps) for key, steps in routes.items()}


def approach(seed, count):
    if type(count) is not int or count < 1:
        raise ValueError("At least one situation is required")
    rng = random.Random(seed)
    cases = [variations(p.draw(rng), rng) for _ in range(count)]
    return {name: [c[name] for c in cases] for name in ROUTES}


def evaluate(make: p.Factory, *, seed=0, count=64):
    """Run the same policy from birth on three endings of each matched path."""
    results = {}
    for path, trials in approach(seed, count).items():
        arrivals = [
            [
                test.arrival(test.run(make, first, need))
                for first in (0, 1)
                for need in (0, 1)
            ]
            for test in trials
        ]
        results[path] = {
            **p.summarize(arrivals),
            "first_site": sum(row.count(0) for row in arrivals) / (4 * count),
            "second_site": sum(row.count(1) for row in arrivals) / (4 * count),
        }
    return results


def continue_motion(dimension):
    """An actor that executes its own most recent movement again."""

    def step(reading):
        return 0 if reading.previous is None else reading.previous

    return step


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    for name in ("continue", *p.MODES):
        make = (
            continue_motion
            if name == "continue"
            else lambda d, mode=name: p.Reference(d, mode)
        )
        for path, row in evaluate(make, **vars(args)).items():
            print(name, path, " ".join(f"{k}={v:.4f}" for k, v in row.items()))
