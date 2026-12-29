"""Branch a life and reconstruct which physical copy delivered every meal."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.analysis import odometry as o
from alife.analysis import sustenance as s
from alife.analysis import wayfinding as w
from alife.analysis.measurements import decode, encode
from alife.habitats import tiles as h
from alife.habitats.wayfinding import SCALE
from alife.learning.branches import PairedSegment, stack_worlds
from alife.learning.odometry import NOISE
from alife.neural.odometry import MotionController

ARMS = ("intact", "erase", "reverse", "uniform")
BRANCHES = h.BRANCHES


@dataclass(frozen=True)
class Design:
    worlds: int = 96
    before: int = 384
    block: int = 32

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (self.worlds, self.before, self.block)
            )
            or self.before % self.block
        ):
            raise ValueError("Use positive counts and whole blocks before the fork")

    @property
    def end(self):
        return self.before + 3 * self.block


DESIGN = Design()


@torch.inference_mode()
def sample(
    model, mixture, network, terrain, seed, *, design=DESIGN, device="cpu", capture=0
):
    dimension = len(terrain.shape)
    n = design.worlds
    records = {}
    layout = {}
    for arm in ARMS:
        actor = MotionController(
            model, network, terrain.actions, dimension, condition=arm
        )
        engine = h.build(terrain, mixture, actor, motion_noise=NOISE).to(device)
        initial = engine.start(n, seed=seed)
        geometry = w.geometry(initial)
        for key, x in geometry.items():
            if layout.setdefault(key, x) != x:
                raise ValueError("Unmatched initial conditions")

        def run(engine):
            return PairedSegment(
                engine, o.measure, worlds=n, block=design.block, capture=capture
            )

        at_fork, first = run(engine)(initial, design.before)
        starts = [h.restrict(at_fork, key) for key in BRANCHES]
        _, trace = run(engine)(stack_worlds(starts), design.end)
        data = {"prefix": encode(first[..., 0].T.cpu())}
        for key, branch, part in zip(BRANCHES, starts, trace.split(n, 1), strict=True):
            path = torch.cat((first, part)).cpu()
            noise = w.pack_disturbance(w.quantum(path[..., 6 + dimension :]))
            if layout.setdefault("disturbance", noise) != noise:
                raise ValueError("Unmatched movement disturbance")
            data[key] = {
                "motor": encode(part[..., 0].T.cpu()),
                "effects": s.digest(path[..., 1:6]),
                "positions": w.position_digest(w.quantum(path[..., 6 : 6 + dimension])),
                "keep": branch.fields["keep"].tolist(),
            }
        records[arm] = data
    return {"layout": layout, "records": records}


def copy_history(copies, intake):
    """Previous delivery of each kind strictly before this movement."""
    t = len(copies)
    numbers = torch.arange(1, t + 1)[:, None, None]
    latest = (numbers * intake).cummax(0).values
    index = torch.cat((torch.zeros_like(latest[:1]), latest[:-1]))
    where = (index - 1).clamp_min(0).unsqueeze(-1).expand_as(copies)
    return torch.gather(copies, 0, where), index > 0


def crossed(offset, movement, radius):
    """Independent closest-approach calculation in unwrapped fixed-point units."""
    start = offset.double()
    velocity = movement.unsqueeze(-2).double()
    u = -(start * velocity).sum(-1) / velocity.square().sum(-1).clamp_min(1)
    closest = start + u.clamp(0, 1).unsqueeze(-1) * velocity
    r2 = (SCALE * radius) ** 2
    return (start.square().sum(-1) > r2) & (closest.square().sum(-1) <= r2)


def recover(data, key, layout, terrain, design):
    """Retain the requested copies at the fork, integrate all motion without wrapping."""
    t, wcount, at = design.end, design.worlds, design.before
    raw = data[key]
    prefix = decode(data["prefix"], torch.Size([wcount, at]))
    suffix = decode(raw["motor"], torch.Size([wcount, t - at]))
    motor = torch.cat((prefix, suffix), 1).T
    return reconstruct(motor, raw, key, layout, terrain, at=at)


def reconstruct(motor, raw, key, layout, terrain, *, at=0):
    """Check one unwrapped trajectory, optionally restricting supplies from birth."""
    bounds, start, centers, vectors, noise = layout
    t, wcount = noise.shape[:2]
    if type(at) is not int or not 0 <= at < t or motor.shape != (t, wcount):
        raise ValueError("Supply a full movement sequence and valid fork")
    if (
        motor.dtype != torch.long
        or (motor < 0).any()
        or (motor >= terrain.actions).any()
    ):
        raise ValueError("Unknown movement")
    motion = vectors[torch.arange(wcount), motor] + noise
    after = start + motion.cumsum(0)
    if w.position_digest(after % bounds) != raw["positions"]:
        raise ValueError("Invalid path")
    before = torch.cat((start[None], after[:-1]))
    offset = before.unsqueeze(-2) - centers
    copies = (offset + bounds // 2) // bounds
    all_meals = crossed(offset - copies * bounds, motion, terrain.radius)
    previous, seen = copy_history(copies, all_meals)
    if key == "repeated":
        selected = torch.zeros_like(copies[at])
        intake = all_meals
    else:
        selected = copies[at]
        if key == "last":
            selected = torch.where(seen[at].unsqueeze(-1), previous[at], selected)
        elif key != "nearest":
            raise ValueError("Unknown fork")
        single = crossed(offset[at:] - selected * bounds, motion[at:], terrain.radius)
        intake = torch.cat((all_meals[:at], single))
    if raw["keep"] != selected.tolist():
        raise ValueError("Retained sources changed")
    times = torch.arange(1, t + 1)[:, None, None]
    last = (times * intake).cummax(0).values
    stores = (s.LEVELS - times + last).clamp_min(0)
    effects = torch.cat((intake.sum(-1, keepdim=True), intake, stores), -1)
    if s.digest(effects) != raw["effects"]:
        raise ValueError("Invalid physical consequences")
    return motor[at:], intake[at:], stores[at:], copies[at:], previous[at:], seen[at:]


def compare(motor, meals, other_motor, other_meals, *, uniform=False):
    """The first changed experience can only be a missed intake."""
    changed = (meals != other_meals).any(-1)
    first = changed & (changed.long().cumsum(0) == 1)
    before = changed.long().cumsum(0) == changed.long()
    moving = motor != other_motor
    if (moving & before).any() or (uniform and moving.any()):
        raise ValueError("A command changed before the histories could differ")
    if (other_meals & ~meals & first.unsqueeze(-1)).any():
        raise ValueError("A new supply appeared at a removed source")
    return {
        "missed": first.any(0).double().mean().view(1),
        "changed": moving.double().mean().view(1),
    }


def metrics(meals, stores):
    def blocks(x):
        return x.double().reshape(3, -1).mean(-1)

    lower = stores.amin(-1)
    reserve = blocks(lower) / s.LEVELS
    return {
        "reserve": reserve,
        "late": reserve[1:].mean().view(1),
        "supplied": blocks(lower > 0),
        "found": meals.any(0).all(-1).double().mean().view(1),
        "meals": meals.sum((0, 2)).double().mean().view(1),
    }


def inspect(data, terrain, design=DESIGN):
    layout = w.board(data["layout"], terrain, design)
    if set(data["records"]) != set(ARMS):
        raise ValueError("Missing controller")
    result = {}
    for arm, row in data["records"].items():
        if set(row) != {"prefix", *BRANCHES}:
            raise ValueError("Missing branch")
        reference = None
        for key in BRANCHES:
            motor, meals, stores, copies, previous, seen = recover(
                row, key, layout, terrain, design
            )
            report = metrics(meals, stores)
            if key == "repeated":
                reference = (motor, meals)
                different = (copies != previous).any(-1)
                eligible = seen & meals
                report["eligible"] = eligible.sum().double().view(1)
                report["new_copy"] = (
                    different[eligible].double().mean().view(1)
                    if eligible.any()
                    else None
                )
            else:
                report.update(
                    compare(*reference, motor, meals, uniform=arm == "uniform")
                )
                for k in ("late", "reserve", "found", "supplied", "meals"):
                    result[f"{arm}.repeated-{key}.{k}"] = (
                        result[f"{arm}.repeated.{k}"] - report[k]
                    )
            result.update({f"{arm}.{key}.{k}": x for k, x in report.items()})
    for alt in ARMS[1:]:
        for branch in BRANCHES[1:]:
            k = f"repeated-{branch}.late"
            result[f"intact-{alt}.{k}"] = result["intact." + k] - result[alt + "." + k]
    return result
