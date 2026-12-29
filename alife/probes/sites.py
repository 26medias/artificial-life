"""Does need redirect a return to the right former feeding site?

This file needs only Python 3.11+. Run it directly or pass a factory for
your own stateful agent to evaluate(). Only Reading crosses into the actor.
Geometry, site order and the assigned nutrient are private to the test.
"""

from __future__ import annotations

import argparse
import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import product

SCALE = 1 << 16
RADIUS = 0.5
STEP = 0.75
MOVES = 6
SHAPES = {
    "opposite": ((2, 0), (-2, 0)),
    "diagonal": ((2, 1), (-2, -1)),
    "corner": ((2, 0), (0, 2)),
}
MODES = ("uniform", "last", "scarce")
Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Reading:
    """Previous executed command, receptor outputs and fresh motor quantiles."""

    previous: int | None
    motion: Vector
    intake: tuple[int, int]
    internal: tuple[float, float]
    texture: Vector
    draws: Vector


Actor = Callable[[Reading], int]
Factory = Callable[[int], Actor]


def add(u, v):
    return tuple(x + y for x, y in zip(u, v, strict=True))


def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def along(u, scale):
    return tuple(x * scale for x in u)


def entry(offset, velocity):
    """First contact time on a single movement. The offset is body minus site."""
    c = dot(offset, offset) - RADIUS**2
    if c <= 0:
        return 0.0
    a = dot(velocity, velocity)
    b = -dot(offset, velocity)
    determinant = b * b - a * c
    if b <= 0 or determinant < 0:
        return math.inf
    t = c / (b + math.sqrt(determinant))
    return t if t <= 1 else math.inf


def wiring(rng, d):
    """Uniformly oriented perpendicular steps with randomized command labels."""
    basis = []
    while len(basis) < d:
        v = tuple(rng.gauss(0, 1) for _ in range(d))
        for u in basis:
            v = add(v, along(u, -dot(v, u)))
        length = math.sqrt(dot(v, v))
        if length > 1e-8:
            basis.append(along(v, 1 / length))
    steps = [tuple(round(x * STEP * SCALE) / SCALE for x in v) for v in basis]
    steps.extend([along(v, -1) for v in steps])
    ids = list(range(2 * d))
    rng.shuffle(ids)
    return tuple(steps[k] for k in ids), tuple(ids.index(k) for k in range(2 * d))


def route(rng, start, end, labels):
    d = len(labels) // 2
    commands = []
    for j, (a, b) in enumerate(zip(start, end, strict=True)):
        commands.extend([labels[j + (d if b < a else 0)]] * abs(a - b))
    rng.shuffle(commands)
    return tuple(commands)


@dataclass(frozen=True, slots=True)
class Trial:
    """The host's private draw for four lives with the same physical history."""

    motors: tuple[Vector, ...]
    sites: tuple[Vector, Vector]
    guide: tuple[int, ...]
    arrivals: tuple[int, int]
    noise: tuple[Vector, ...]
    texture: tuple[Vector, ...]
    draws: tuple[Vector, ...]
    gusts: tuple[Vector, ...]

    @property
    def dimension(self):
        return len(self.motors) // 2

    def step(self, command, free):
        if type(command) is not int or not 0 <= command < len(self.motors):
            raise ValueError("Choose an integer in the motor range")
        return add(self.motors[command], self.gusts[free])

    def guide_frames(self, first):
        """Readings before each forced command. Release observes the final move."""
        if first not in (0, 1):
            raise ValueError("Expected a nutrient index")
        zeros = (0.0,) * self.dimension
        previous = None
        stores = (1.0, 1.0)
        for t, command in enumerate(self.guide):
            intake = (
                int(t == self.arrivals[first]),
                int(t == self.arrivals[1 - first]),
            )
            if previous is not None:
                stores = tuple(
                    1.0 if pulse else max(0.0, s - 1 / 16)
                    for s, pulse in zip(stores, intake, strict=True)
                )
            motion = (
                zeros if previous is None else add(self.motors[previous], self.noise[t])
            )
            yield Reading(
                previous, motion, intake, stores, self.texture[t], self.draws[t]
            )
            previous = command

    def release(self, need):
        """Hold all inputs but the two stores fixed at the fork."""
        if need not in (0, 1):
            raise ValueError("Expected the index of the lower store")
        previous = self.guide[-1]
        return self.free_frame(0, need, previous, self.motors[previous])

    def free_frame(self, j, need, previous, movement):
        t = len(self.guide) + j
        s = ((8 - j) / 16, (14 - j) / 16)
        return Reading(
            previous,
            add(movement, self.noise[t]),
            (0, 0),
            s if need == 0 else s[::-1],
            self.texture[t],
            self.draws[t],
        )

    def run(self, make: Factory, first: int, need: int):
        """Start a new actor. Its proposed commands are ignored during guidance."""
        act = make(self.dimension)
        for reading in self.guide_frames(first):
            act(reading)
        reading = self.release(need)
        history = []
        for j in range(MOVES):
            k = act(reading)
            motion = self.step(k, j)
            history.append(k)
            if j + 1 < MOVES:
                reading = self.free_frame(j + 1, need, k, motion)
        return tuple(history)

    def arrival(self, commands: Sequence[int]):
        """Return first site (0), second (1), miss (2) or simultaneous entry (3)."""
        if len(commands) != MOVES:
            raise ValueError("Expected a full unrewarded trajectory")
        position = (0.0,) * self.dimension
        first = 2
        for j, k in enumerate(commands):
            movement = self.step(k, j)
            if first != 2:
                continue
            a, b = (entry(add(position, along(p, -1)), movement) for p in self.sites)
            if math.isfinite(min(a, b)):
                first = 3 if a == b else int(b < a)
            position = add(position, movement)
        return first


def draw(rng: random.Random, dimension=2, shape="opposite"):
    if type(dimension) is not int or dimension not in (2, 3) or shape not in SHAPES:
        raise ValueError("Use a plane or volume and a known arrangement")
    d = dimension
    motors, labels = wiring(rng, d)
    sites = tuple(
        add(along(motors[labels[0]], x), along(motors[labels[1]], y))
        for x, y in SHAPES[shape]
    )
    calibration = list(range(2 * d))
    rng.shuffle(calibration)
    calibration.append(rng.randrange(2 * d))
    a, b = SHAPES[shape]
    between = route(rng, a, b, labels)
    after = route(rng, b, (0, 0), labels)
    guide = tuple(calibration) + between + after
    t = len(guide) + MOVES
    noise = tuple(tuple(0.02 * rng.gauss(0, 1) for _ in range(d)) for _ in range(t))
    texture = tuple(tuple(0.035 * rng.gauss(0, 1) for _ in range(12)) for _ in range(t))
    draws = tuple(tuple(rng.random() for _ in range(2 * d)) for _ in range(t))
    gusts = tuple(
        tuple(rng.randrange(-SCALE // 16, SCALE // 16) / SCALE for _ in range(d))
        for _ in range(MOVES)
    )
    return Trial(
        motors,
        sites,
        guide,
        (len(calibration), len(calibration) + len(between)),
        noise,
        texture,
        draws,
        gusts,
    )


class Reference:
    """Designed comparisons using measured commands, pulses and displacement."""

    def __init__(self, dimension, mode):
        if mode not in MODES:
            raise ValueError("Unknown reference policy")
        self.mode = mode
        self.zero = (0.0,) * dimension
        self.means = [self.zero] * (2 * dimension)
        self.counts = [0] * len(self.means)
        self.records = [None, None]
        self.last = None

    def __call__(self, x: Reading):
        if self.mode == "uniform":
            return max(range(len(x.draws)), key=x.draws.__getitem__)
        if x.previous is not None:
            k = x.previous
            n = self.counts[k] + 1
            mean = self.means[k]
            self.means[k] = add(mean, along(add(x.motion, along(mean, -1)), 1 / n))
            self.counts[k] = n
        for k, pulse in enumerate(x.intake):
            if pulse:
                self.records[k] = self.zero
                self.last = k
            elif self.records[k] is not None:
                self.records[k] = add(self.records[k], x.motion)
        target = (
            self.last if self.mode == "last" else int(x.internal[1] < x.internal[0])
        )
        if target is None or self.records[target] is None:
            return 0
        delta = self.records[target]
        return min(
            range(len(self.means)),
            key=lambda k: math.dist(self.means[k], along(delta, -1)),
        )


def summarize(arrivals: Iterable[Sequence[int]]):
    """Each row lists (first nutrient, lower store) in lexicographic order."""
    n = correct = wrong = miss = tie = both = opposite = 0
    for row in arrivals:
        if len(row) != 4 or any(k not in (0, 1, 2, 3) for k in row):
            raise ValueError("Supply first-site indices for all four copies")
        outcomes = []
        for k, target in zip(row, (0, 1, 1, 0), strict=True):
            n += 1
            correct += k == target
            wrong += k == 1 - target
            miss += k == 2
            tie += k == 3
            outcomes.append(int(k == target) - int(k == 1 - target))
        for a, b in (outcomes[:2], outcomes[2:]):
            both += a == b == 1
            opposite += a == b == -1
    if n == 0:
        raise ValueError("At least one situation is needed")
    return {
        "score": (correct - wrong) / n,
        "correct": correct / n,
        "wrong": wrong / n,
        "miss": miss / n,
        "tie": tie / n,
        "both": 2 * both / n,
        "opposite": 2 * opposite / n,
    }


def evaluate(make: Factory, *, seed=0, count=64, dimension=2, shape="opposite"):
    """Score a new policy. The factory takes dimension and returns a fresh actor."""
    if type(count) is not int or count <= 0:
        raise ValueError("Expected a positive number of situations")
    rng = random.Random(seed)

    def arrival_rows():
        for _ in range(count):
            test = draw(rng, dimension, shape)
            yield [
                test.arrival(test.run(make, first, need))
                for first, need in product(range(2), repeat=2)
            ]

    return summarize(arrival_rows())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=2)
    parser.add_argument("--shape", choices=SHAPES, default="opposite")
    args = parser.parse_args()
    for name in MODES:
        result = evaluate(lambda d, mode=name: Reference(d, mode), **vars(args))
        print(name, " ".join(f"{k}={v:.4f}" for k, v in result.items()))
