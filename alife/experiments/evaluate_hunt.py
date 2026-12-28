"""Simultaneous collective travel and survival against learned optical hunters."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.analysis.movement import kinematics, longest_streak, travel_conditions
from alife.experiments.archive import load, save
from alife.experiments.collective import simulation
from alife.experiments.group_tests import controls
from alife.experiments.hunt import REACH, SEARCH, SEEDS, build, habitat, objective, read
from alife.spatial import normalize


@dataclass(frozen=True)
class Assay:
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

    def arena(self, reach):
        return replace(habitat(reach), projection_steps=self.corrections)


BASE = Assay()
STRICT = replace(BASE, corrections=12, seed=148099)
BOOT = 148037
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
OPPONENTS = ("hunter", "other", "straight")
CASES = {
    "intact": ("intact", "intact"),
    "masked": ("intact", "occluded"),
    "scrambled": ("intact", "scrambled"),
    "blind": ("occluded", "occluded"),
    "initial": ("unselected", "intact"),
    "neutral": ("neutral", "intact"),
    "straight": ("straight", "intact"),
}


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


@torch.inference_mode()
def movement(sim, cfg):
    arena = sim.habitat.cfg
    if arena.threat:
        raise ValueError("Movement requires constant census without a pursuer")
    state = sim.start(cfg.worlds, seed=cfg.seed)
    points, velocities = [], []
    for t in range(cfg.steps):
        state = sim(state).state
        body = state.groups["cohort"].body
        if t >= cfg.start - cfg.window + 1:
            velocities.append(body["velocity"])
        if t >= cfg.start:
            points.append(body["position"])
    if not state.groups["cohort"].alive.all():
        raise RuntimeError("Unexpected change of census")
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


@torch.inference_mode()
def survival(sim, cfg):
    """Keep the first tick removed, or the full time if still alive."""
    if not sim.habitat.cfg.lethal:
        raise ValueError("A lethal arena is required")
    state = sim.start(cfg.worlds, seed=cfg.seed)
    time = torch.zeros_like(state.groups["cohort"].uid)
    for _ in range(cfg.steps):
        state = sim(state).state
        time.add_(state.groups["cohort"].alive)
    return time.tolist()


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


def survival_rows(cfg, arena, raw):
    if set(raw) != set(OPPONENTS):
        raise ValueError("Must measure all pursuers")
    rows = {}
    for name, data in raw.items():
        x = torch.tensor(data)
        if (
            x.dtype != torch.long
            or x.shape != (cfg.worlds, arena.count)
            or x.min() < 0
            or x.max() > cfg.steps
        ):
            raise ValueError("Invalid removal times")
        ordered = x.sort(-1).values
        if (
            (ordered.diff(dim=1) <= arena.cooldown) & (ordered[:, 1:] < cfg.steps)
        ).any():
            raise ValueError("Captures too close in time")
        rows[name] = x.double().mean(-1)
        rows[f"{name}_left"] = (x == cfg.steps).double().mean(-1)
        rows[f"{name}_first"] = ordered[:, 0].double()
    return rows


def analyze(cfg, arena, data):
    values = movement_rows(cfg, arena, data)
    values.update(survival_rows(cfg, arena, data["times"]))
    return {k: y.mean().item() for k, y in values.items()}


def setup(root, reach, seed, other, device, search=SEARCH):
    own = read(root, reach, seed, cfg=search)
    alt = read(root, reach, other, cfg=search)["hunter"]
    d = len(alt)
    # Generate the unselected and random-rank comparisons on CPU for
    # independently reproducible coefficients during both CPU and GPU audits.
    refs = {
        k: w.to(device)
        for k, w in controls(search, d, objective(seed, "intact"), "cpu").items()
    }
    return {
        **{k: x.to(device) for k, x in own.items()},
        **refs,
        "other": alt.to(device),
    }


def evaluate(policies, cfg, reach, case, search=SEARCH):
    model, eye = CASES[case]
    arena = cfg.arena(reach)
    w = policies[model][None]
    sim = simulation(replace(arena, threat=False), w, search.hidden, eye=eye)
    raw = movement(sim, cfg)
    raw["times"] = {}
    for k in OPPONENTS:
        sim = build(arena, w, policies[k][None], hidden=search.hidden, eye=eye)
        raw["times"][k] = survival(sim, cfg)
    return raw


def summarize(records):
    """Aggregate arenas and ticks first. Resample only matched fit indices."""
    result = {}
    for reach, rows in records.items():
        metrics = list(rows[0]["intact"])
        values = {
            case: torch.tensor(
                [[r[case][k] for k in metrics] for r in rows], dtype=torch.float64
            )
            for case in CASES
        }
        differences = {
            k: values["intact"] - x for k, x in values.items() if k != "intact"
        }
        curves = paired_curves(differences, seed=BOOT, repeats=32768)
        result[reach] = {
            "means": {
                k: dict(zip(metrics, x.mean(0).tolist(), strict=True))
                for k, x in values.items()
            },
            "intact_minus": {
                k: {
                    name: {field: v[j] for field, v in r.items()}
                    for j, name in enumerate(metrics)
                }
                for k, r in curves["estimates"].items()
            },
        }
    return {
        "fits": records,
        "statistics": result,
        "repeats": 32768,
        "bootstrap_seed": BOOT,
    }


def study(
    root,
    out,
    device,
    *,
    cfg=BASE,
    seeds=SEEDS,
    reaches=tuple(REACH),
    search=SEARCH,
    resume=False,
    audit=False,
    limit=None,
):
    if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Need at least two different pursuers")
    records = {r: [] for r in reaches}
    start = monotonic()
    for i, seed in enumerate(seeds):
        other = seeds[(i + 1) % len(seeds)]
        if limit is not None and i >= limit:
            return records
        for reach in reaches:
            arena = cfg.arena(reach)
            policies = setup(root, reach, seed, other, device, search)
            settings = {
                "cfg": asdict(cfg),
                "search": asdict(search),
                "seed": seed,
                "other": other,
                "arena": asdict(arena),
                "weights": {k: w.tolist() for k, w in policies.items()},
            }
            row = {}
            for case in CASES:
                path = out / reach / f"{seed}-{case}.json.gz"
                cached = audit or (resume and path.exists())
                if cached:
                    record = load(path)
                    prev = record["settings"]
                    if prev != settings or record["case"] != case:
                        raise ValueError("Different source or treatment")
                    raw = record["measurements"]
                else:
                    raw = evaluate(policies, cfg, reach, case, search)
                values = analyze(cfg, arena, raw)
                if not cached:
                    save(
                        path,
                        {
                            "settings": settings,
                            "case": case,
                            "measurements": raw,
                            "device": str(device),
                            "torch": str(torch.__version__),
                        },
                    )
                row[case] = values
            records[reach].append(row)
            print(
                reach,
                seed,
                "joint",
                round(row["intact"]["joint"], 4),
                "ticks",
                *(round(row[k]["hunter"], 3) for k in ("intact", "blind", "masked")),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    report = {"cfg": asdict(cfg), "seeds": list(seeds), **summarize(records)}
    path = out / "summary.json"
    if audit:
        if load(path) != report:
            raise ValueError("Summary differs from measured trajectories")
    else:
        save(path, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/hunt"))
    p.add_argument("--out", type=Path, default=Path("runs/hunt-eval"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int)
    args = vars(p.parse_args())
    study(cfg=STRICT if args.pop("strict") else BASE, **args)
