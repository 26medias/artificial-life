"""Batched adapter and independent trajectory check for the standard-library probe."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from alife.analysis.measurements import decode, encode
from alife.core import Layout
from alife.neural.odometry import MotionController
from alife.probes import sites as p

ARMS = ("intact", "hide", "erase", "exchange")
FITS = ("fixed", "repeated")
COPIES = ((0, 0), (0, 1), (1, 0), (1, 1))


@dataclass(frozen=True)
class Draws:
    """Only the action quantiles at the present tick are available to the brain."""

    quantiles: torch.Tensor

    def uniform(self, *shape, dtype):
        if self.quantiles.shape != shape or self.quantiles.dtype != dtype:
            raise ValueError("Expected one decision draw per actor and command")
        return self.quantiles


def cases(seed, count, dimension, shape):
    if type(count) is not int or count <= 0:
        raise ValueError("Expected at least one test situation")
    source = random.Random(seed)
    return [p.draw(source, dimension, shape) for _ in range(count)]


def as_batch(data, dtype=torch.float32):
    return torch.tensor(data, dtype=dtype)


class Batch:
    """Use one controller row for each of the four copies of each situation."""

    def __init__(self, trials, device="cpu"):
        self.trials = trials
        self.worlds = n = len(trials)
        self.dimension = d = trials[0].dimension
        self.length = m = len(trials[0].guide)
        if any(t.dimension != d or len(t.guide) != m for t in trials):
            raise ValueError("Batch trials from one arrangement and body")
        self.layout = Layout(4 * n, 1, device)

        def tensor(name, dtype=torch.float32):
            return as_batch([getattr(t, name) for t in trials], dtype).to(device)

        # The tensors carrying world geometry never enter a policy call.
        self.motors = tensor("motors")
        self.gusts = tensor("gusts")
        self.commands = tensor("guide", torch.long)
        self.errors = tensor("noise")
        self.texture = tensor("texture")
        self.draws = tensor("draws")
        self.arrivals = tensor("arrivals", torch.long)
        self.lower = (
            as_batch([[8 / 16, 14 / 16], [14 / 16, 8 / 16]] * 2)
            .to(device)
            .repeat_interleave(n, 0)
            .unsqueeze(1)
        )
        self.rows = torch.arange(n, device=device).repeat(4)
        self.pulses = torch.cat(
            (self.arrivals.repeat(2, 1), self.arrivals.flip(1).repeat(2, 1))
        ).unsqueeze(1)

    def frame(self, t, motion, stores, pulse):
        image = self.texture[self.rows, t].unsqueeze(1)
        observed = motion + self.errors[self.rows, t].unsqueeze(1) if t else motion
        return (
            {"texture": image, "motion": observed, "internal": stores, "intake": pulse},
            Draws(self.draws[self.rows, t].unsqueeze(1)),
        )

    def guidance(self):
        stores = self.layout.full(1.0, 2)
        movement = self.layout.zeros(self.dimension)
        for t in range(self.length):
            pulse = (self.pulses == t).float()
            if t:
                stores = ((stores - 1 / 16).clamp_min(0) + pulse).clamp_max(1)
            executed = self.commands[self.rows, t]
            yield *self.frame(t, movement, stores, pulse), executed.unsqueeze(1)
            movement = self.motors[self.rows, executed].unsqueeze(1)

    def prepare(self, brain):
        memory = brain.initial(self.layout, {})
        for obs, draws, executed in self.guidance():
            out = brain(obs, memory, {}, draws)
            memory = {**out.memory, "command": executed}
        return memory

    def free(self, brain, memory, *, hide=False, on_release=None):
        # The last forced displacement closes at release. The brain's two
        # active records both add that same vector, so exchanging them commutes
        # with this final update. No intake occurs at or after release.
        last = self.commands[self.rows, -1]
        movement = self.motors[self.rows, last].unsqueeze(1)
        logs = []
        for j in range(p.MOVES):
            stores = torch.full_like(self.lower, 0.5) if hide else self.lower - j / 16
            obs, draws = self.frame(
                self.length + j, movement, stores, self.layout.zeros(2)
            )
            out = brain(obs, memory, {}, draws)
            if j == 0 and on_release is not None:
                out = on_release(brain, memory, draws, out)
            k = out.actions["motor"][:, 0]
            logs.append(k)
            memory = out.memory
            movement = (self.motors[self.rows, k] + self.gusts[self.rows, j]).unsqueeze(
                1
            )
        return torch.stack(logs, -1).reshape(4, self.worlds, p.MOVES)

    @torch.inference_mode()
    def measure(self, encoder, networks):
        if set(networks) != set(FITS):
            raise ValueError("Expected both training conditions")
        result = {}
        for method, network in networks.items():
            brain = MotionController(
                encoder, network, 2 * self.dimension, self.dimension
            ).to(self.layout.device)
            memory = self.prepare(brain)
            if not memory["recorded"].all():
                raise ValueError("Both records must precede release")
            for arm in ARMS:
                state = memory
                brain.condition = "erase" if arm == "erase" else "intact"
                if arm == "exchange":
                    state = {**memory, "displacement": memory["displacement"].flip(-2)}
                commands = self.free(brain, state, hide=arm == "hide")
                result[f"{method}.{arm}"] = encode(commands.cpu())
        return result


def reference(trials, mode):
    """Use the independent plain Python actors, with no geometry in their inputs."""
    if mode not in p.MODES:
        raise ValueError("Expected a designed comparator")

    def factory(d):
        return p.Reference(d, mode)

    return encode(
        as_batch(
            [[t.run(factory, i, j) for t in trials] for i, j in COPIES], torch.long
        )
    )


def arrivals(trials, commands):
    """Closest point on each segment. The reference host solves a quadratic."""
    n = len(trials)
    if (
        commands.shape != (4, n, p.MOVES)
        or commands.min() < 0
        or commands.max() >= len(trials[0].motors)
    ):
        raise ValueError("Invalid movement archive")
    motors = as_batch([t.motors for t in trials], torch.float64)
    gusts = as_batch([t.gusts for t in trials], torch.float64)
    sites = as_batch([t.sites for t in trials], torch.float64)
    moves = motors[torch.arange(n)[None, :, None], commands] + gusts
    # Each step is shorter than the clear gap between the two surfaces.
    # Hence only one site can ever be reached in the first hit movement.
    clearance = (sites[:, 0] - sites[:, 1]).norm(dim=-1) - 2 * p.RADIUS
    if not (moves.norm(dim=-1).amax((0, 2)) < clearance).all():
        raise ValueError("The two surfaces could be crossed in one step")
    start = moves.cumsum(2) - moves
    to_site = sites[:, None] - start.unsqueeze(-2)
    v = moves.unsqueeze(-2)
    t = ((to_site * v).sum(-1) / v.square().sum(-1)).clamp(0, 1)
    hit = (to_site - t.unsqueeze(-1) * v).square().sum(-1) <= p.RADIUS**2
    time = torch.arange(p.MOVES)[None, None, :, None].expand_as(hit)
    earliest = time.masked_fill(~hit, p.MOVES).amin(-2)
    move, which = earliest.min(-1)
    return which.masked_fill(move == p.MOVES, 2)


def outcomes(row):
    out = p.summarize(row.T.tolist())
    for name, k in (("older", 0), ("newer", 1)):
        indices = [i for i, (first, need) in enumerate(COPIES) if (first ^ need) == k]
        values = row[indices]
        out[name] = float(
            (values == k).double().mean() - (values == 1 - k).double().mean()
        )
    if abs(out["score"] - (out["older"] + out["newer"]) / 2) > 1e-12:
        raise ValueError("Order contrasts do not match")
    return out


def check_commands(trials, raw, *, hide, independent=False, locations=False):
    """Validate a single policy and score its paths using both copies of each need."""
    commands = decode(raw, torch.Size((4, len(trials), p.MOVES)))
    if hide and not commands[0::2].equal(commands[1::2]):
        raise ValueError("Unavailable reserve readings affected commands")
    who = arrivals(trials, commands)
    if independent:
        # Compute the result separately with just the portable host.
        other = as_batch(
            [
                [t.arrival(path) for t, path in zip(trials, rows, strict=True)]
                for rows in commands.tolist()
            ],
            torch.long,
        )
        if not other.equal(who):
            raise ValueError("Independent arrival geometry disagrees")
    row = outcomes(who)
    if locations:
        row["first_site"] = float((who == 0).double().mean())
        row["second_site"] = float((who == 1).double().mean())
    if hide and (row["score"] or row["both"] or row["opposite"]):
        raise ValueError("A reserve-independent policy scored a preference")
    return row


def inspect(trials, archives, *, independent=False, locations=False):
    expected = {f"{a}.{b}" for a in FITS for b in ARMS} | set(p.MODES)
    if set(archives) != expected:
        raise ValueError("Missing trained or designed policy")
    metrics = {}
    for key, raw in archives.items():
        row = check_commands(
            trials,
            raw,
            hide=key.endswith(".hide") or key in ("last", "uniform"),
            independent=independent,
            locations=locations,
        )
        for name, value in row.items():
            metrics[f"{key}.{name}"] = [value]
    for arm in ARMS:
        for name in ("score", "both", "correct", "wrong", "miss"):
            metrics[f"fixed-repeated.{arm}.{name}"] = [
                metrics[f"fixed.{arm}.{name}"][0] - metrics[f"repeated.{arm}.{name}"][0]
            ]
    for method in FITS:
        for arm in ARMS[1:]:
            metrics[f"{method}.intact-{arm}.score"] = [
                metrics[f"{method}.intact.score"][0]
                - metrics[f"{method}.{arm}.score"][0]
            ]
    return metrics
