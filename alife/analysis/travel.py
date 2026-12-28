"""Shared measurements for time-resolved collective travel and spacing."""

from dataclasses import dataclass

import torch

from alife.analysis.movement import kinematics, longest_streak, travel_conditions
from alife.spatial import normalize


@dataclass(frozen=True)
class Travel:
    seed: int = 148013
    worlds: int = 256
    steps: int = 192
    start: int = 96
    window: int = 16
    agreement: float = 0.9
    separation: float = 0.35
    progress: float = 0.8
    coverage: float = 0.75
    radius: float = 0.65
    corrections: int = 4

    def __post_init__(self):
        if (
            min(self.window, self.worlds, self.corrections) < 1
            or not self.window - 1 <= self.start < self.steps
        ):
            raise ValueError("Need positive dimensions and sufficient prior headings")


FLAGS = ("aligned", "close", "moving", "connected")
METRICS = (
    "polarization",
    "nearest_distance",
    "nearest_alignment",
    "largest_component",
    "overlap_1pct",
    "overlap_10pct",
    "mean_neighbors",
)


def encode(flags):
    """Time-major masks into one byte per tick for each world, low bit first."""
    code = sum(flags[k].to(torch.uint8) << j for j, k in enumerate(FLAGS))
    return [bytes(row).hex() for row in code.T.cpu().tolist()]


def decode(cfg, data):
    if len(data) != cfg.worlds or any(
        not isinstance(x, str) or len(x) != 2 * (cfg.steps - cfg.start) for x in data
    ):
        raise ValueError("Expected four flags at each measured time in every world")
    bits = torch.tensor([list(bytes.fromhex(x)) for x in data], dtype=torch.uint8).T
    if bits.max() >= 16 or bits.shape != (cfg.steps - cfg.start, cfg.worlds):
        raise ValueError("Invalid travel indicators")
    return {k: ((bits >> j) & 1).bool() for j, k in enumerate(FLAGS)}


def describe_motion(velocities, points, arena, cfg):
    """Use final positions and enough prior velocities for all rolling windows."""
    if (
        len(velocities) != cfg.steps - cfg.start + cfg.window - 1
        or len(points) != cfg.steps - cfg.start
    ):
        raise ValueError("Unexpected trajectory length")
    v = torch.stack(velocities)
    mean = normalize(v).mean(2)
    stats = kinematics(
        arena.box,
        torch.cat(points),
        v[-len(points) :].flatten(0, 1),
        radius=cfg.radius,
        diameter=2 * arena.radius,
    )
    sample = {k: stats[k].view(len(points), cfg.worlds) for k in METRICS}
    flags = travel_conditions(
        mean,
        sample["nearest_distance"],
        sample["largest_component"],
        window=cfg.window,
        agreement=cfg.agreement,
        separation=cfg.separation,
        progress=cfg.progress,
        coverage=cfg.coverage,
    )
    return {
        "geometry": {k: x.mean(0).tolist() for k, x in sample.items()},
        "translation": mean[-len(points) :].mean(0).norm(dim=-1).tolist(),
        "flags": encode(flags),
    }


def movement_rows(cfg, arena, raw):
    if set(raw["geometry"]) != set(METRICS):
        raise ValueError("Missing movement measurements")
    rows = {
        k: torch.as_tensor(x, dtype=torch.float64)
        for k, x in {**raw["geometry"], "translation": raw["translation"]}.items()
    }
    if (
        any(x.shape != (cfg.worlds,) or not x.isfinite().all() for x in rows.values())
        or any(
            x.min() < (-1.00001 if k == "nearest_alignment" else -1e-6)
            or x.max()
            > {"mean_neighbors": arena.count - 1, "nearest_distance": arena.side}.get(
                k, 1
            )
            + 1e-5
            for k, x in rows.items()
        )
        or (rows["overlap_10pct"] > rows["overlap_1pct"] + 1e-6).any()
        or (rows["translation"] > rows["polarization"] + 1e-5).any()
        or rows["largest_component"].min() < 1 / arena.count - 1e-6
    ):
        raise ValueError("Invalid geometry or motion")
    flags = decode(cfg, raw["flags"])
    joint = flags["aligned"] & flags["close"] & flags["moving"]
    flags.update(joint=joint, joint_connected=joint & flags["connected"])
    rows.update({k: y.double().mean(0) for k, y in flags.items()})
    rows["longest"] = longest_streak(joint).double()
    if (
        (rows["polarization"] + 1e-6 < rows["aligned"] * cfg.agreement).any()
        or (
            rows["polarization"]
            > cfg.agreement + rows["aligned"] * (1 - cfg.agreement) + 1e-6
        ).any()
        or (
            rows["nearest_distance"] + 1e-6 < (1 - rows["close"]) * cfg.separation
        ).any()
        or (rows["largest_component"] + 1e-6 < rows["connected"] * cfg.coverage).any()
    ):
        raise ValueError("Travel flags disagree with mean geometry")
    return rows
