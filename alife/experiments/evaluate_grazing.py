"""Assess location, sustained travel and survival after selection on covered ground."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.analysis.extraction import pack, replay, unpack
from alife.analysis.travel import Travel, describe_motion, movement_rows
from alife.experiments.archive import load, save
from alife.experiments.grazing import (
    ARENA,
    BARE,
    GROUND,
    LAYER,
    SEARCH,
    SEEDS,
    build,
    read,
)
from alife.experiments.group_tests import controls


@dataclass(frozen=True)
class Assay(Travel):
    seed: int = 150013
    corrections: int = 8
    horizon: int = 384

    def __post_init__(self):
        super().__post_init__()
        if self.horizon < self.steps:
            raise ValueError(
                "Need a complete initial test interval in the survival assay"
            )

    def arena(self, lethal):
        return replace(ARENA, lethal=lethal, projection_steps=self.corrections)


BASE = Assay()
STRICT = replace(BASE, corrections=16, seed=150079)
BOOT = 150043
# Weight source, view of the cohort, surface readings, physical surface.
CASES = {
    "survival": ("survival", "intact", True, LAYER),
    "ground": ("ground", "occluded", True, LAYER),
    "vision": ("vision", "intact", False, LAYER),
    "masked": ("survival", "occluded", True, LAYER),
    "blank": ("survival", "intact", False, LAYER),
    "scrambled": ("survival", "scrambled", True, LAYER),
    "initial": ("unselected", "intact", True, LAYER),
    "neutral": ("neutral", "intact", True, LAYER),
    "straight": ("straight", "intact", True, LAYER),
    "intake": ("intake", "intact", True, LAYER),
    "bare_here": ("bare", "intact", True, LAYER),
    "intake_bare": ("intake", "intact", True, BARE),
    "bare": ("bare", "intact", True, BARE),
}
STRICT_CASES = ("survival", "ground")


def setup(root, seed, *, search=SEARCH):
    policies = read(root, seed, search)
    # These two baselines can be reconstructed on a CPU-only installation.
    refs = controls(search, len(policies["survival"]), seed, "cpu")
    return {**policies, **refs}


def settings(cfg, seed, case, policies, search):
    model, eye, contact, cover = CASES[case]
    return {
        "cfg": asdict(cfg),
        "seed": seed,
        "case": case,
        "search": asdict(search),
        "arena": asdict(cfg.arena(True)),
        "source": model,
        "weights": policies[model].tolist(),
        "eye": eye,
        "contact": contact,
        "ground": asdict(GROUND),
        "cover": asdict(cover),
    }


@torch.inference_mode()
def run(sim, cfg):
    """One survivor test or a full fixed-census recording."""
    a = sim.habitat.cfg
    state = sim.start(cfg.worlds, seed=cfg.seed)
    if a.lethal:
        lifespan = torch.zeros_like(state.groups["cohort"].uid)
        for _ in range(cfg.horizon):
            state = sim(state).state
            lifespan.add_(state.groups["cohort"].alive)
        return lifespan.cpu().tolist()
    points, velocities, path, income = [], [], [], []
    grid = sim.habitat.grid
    for t in range(cfg.steps):
        outcome = sim(state)
        state = outcome.state
        b = state.groups["cohort"].body
        path.append(grid.cell_index(b["position"]))
        income.append(outcome.records["cohort"].events["received"])
        if t >= cfg.start - cfg.window + 1:
            velocities.append(b["velocity"])
        if t >= cfg.start:
            points.append(b["position"])
    if not state.groups["cohort"].alive.all():
        raise ValueError("Fixed census changed")
    return {
        **describe_motion(velocities, points, a, cfg),
        "path": pack(torch.stack(path), GROUND.cells**2),
        "intake": torch.stack(income).double().mean(0).cpu().tolist(),
    }


def evaluate(cfg, case, policies, device, search=SEARCH):
    model, eye, contact, cover = CASES[case]

    def make(lethal):
        return build(
            policies[model].to(device)[None],
            arena=cfg.arena(lethal),
            cover=cover,
            eye=eye,
            contact=contact,
            hidden=search.hidden,
        )

    return {**run(make(False), cfg), "time": run(make(True), cfg)}


def first_loss(received):
    """Number of completed steps before the first nonpositive energy balance."""
    steps, worlds, _ = received.shape
    balance = torch.full_like(received[0], GROUND.reserve)
    first = torch.full((worlds,), steps, dtype=torch.long, device=received.device)
    for t, amount in enumerate(received):
        balance = (balance + amount - GROUND.cost).clamp(0, GROUND.capacity)
        first.masked_fill_((first == steps) & (balance.min(-1).values <= 0), t)
    return first


def analyze(cfg, case, raw):
    """Reproduce the gross receipts on CPU before changing who has access."""
    a = cfg.arena(False)
    values = movement_rows(cfg, a, raw)
    cover = CASES[case][-1]
    life = torch.as_tensor(raw["time"])
    income = torch.as_tensor(raw["intake"], dtype=torch.float64)
    if (
        life.dtype != torch.long
        or life.shape != (cfg.worlds, a.count)
        or life.min() < 0
        or life.max() > cfg.horizon
        or income.shape != life.shape
        or not income.isfinite().all()
        or income.min() < 0
        or income.max() > cover.rate + 1e-6
    ):
        raise ValueError("Invalid removal time or income")
    cells = GROUND.cells**2
    path = unpack(raw["path"], cfg.steps, cfg.worlds, a.count, cells)
    shared = replay(cover, cells, path)
    if not torch.allclose(shared.mean(0), income, rtol=0, atol=2e-6):
        raise ValueError("Surface update differs from the independent contact replay")
    personal = replay(cover, cells, path, private=True)
    if cover == BARE and not torch.allclose(shared, personal, rtol=0, atol=1e-9):
        raise ValueError("Changing who opens a bare surface affected receipts")
    # The two worlds only diverge after the first death. Before that, energy
    # is never an input to the sensory or steering computation.
    observed = life.min(1).values.clamp_max(cfg.steps)
    mismatch = first_loss(shared) != observed
    if mismatch.any():
        # Retain the double precision discrepancy in the report. If the
        # balance is close to zero, check the original settlement precision.
        single = replay(cover, cells, path[:, mismatch], dtype=torch.float32)
        if not torch.equal(first_loss(single), observed[mismatch]):
            raise ValueError("Earliest death disagrees with the contact history")
    values.update(
        alive=life.double().mean(1),
        terminal=(life == cfg.horizon).double().mean(1),
        first_loss=life.min(1).values.double(),
        first_mismatch=mismatch.double(),
        early=life.double().clamp_max(cfg.steps).mean(1),
        intake=income.mean(1),
        private=personal.mean((0, 2)),
        shared_gain=(shared - personal).mean((0, 2)),
        spread=income.std(1),
    )
    return {k: v.mean().item() for k, v in values.items()}


def summarize(records, cases):
    metrics = list(records[0]["survival"])
    values = {
        k: torch.tensor(
            [[row[k][m] for m in metrics] for row in records], dtype=torch.float64
        )
        for k in cases
    }
    diffs = {
        f"survival-{k}": values["survival"] - v
        for k, v in values.items()
        if k != "survival"
    }
    if "intake" in values:
        diffs["intake-bare_here"] = values["intake"] - values["bare_here"]
        diffs["intake_bare-bare"] = values["intake_bare"] - values["bare"]
        diffs["interaction"] = diffs["intake-bare_here"] - diffs["intake_bare-bare"]
    result = paired_curves(diffs, seed=BOOT, repeats=32768)
    return {
        "fits": records,
        "means": {
            k: dict(zip(metrics, x.mean(0).tolist(), strict=True))
            for k, x in values.items()
        },
        "contrasts": {
            k: {
                m: {field: seq[i] for field, seq in group.items()}
                for i, m in enumerate(metrics)
            }
            for k, group in result["estimates"].items()
        },
        "bootstrap_seed": BOOT,
        "repeats": 32768,
    }


def study(
    root,
    out,
    device,
    *,
    seeds=SEEDS,
    cfg=BASE,
    strict=False,
    search=SEARCH,
    resume=False,
    audit=False,
):
    start = monotonic()
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct fit seeds")
    cases = STRICT_CASES if strict else tuple(CASES)
    records = []
    for seed in seeds:
        policies = setup(root, seed, search=search)
        record = {}
        for case in cases:
            path = out / str(seed) / f"{case}.json.gz"
            expected = settings(cfg, seed, case, policies, search)
            cached = audit or (resume and path.exists())
            if cached:
                existing = load(path)
                if existing["settings"] != expected:
                    raise ValueError("Incompatible model or trial settings")
                raw = existing["data"]
            else:
                raw = evaluate(cfg, case, policies, device, search)
            info = analyze(cfg, case, raw)
            record[case] = info
            if not cached:
                save(
                    path,
                    {
                        "settings": expected,
                        "data": raw,
                        "device": str(device),
                        "torch": str(torch.__version__),
                    },
                )
            print(
                seed,
                case,
                "ticks",
                round(info["alive"], 2),
                "joint",
                round(info["joint"], 4),
                "income",
                round(info["intake"], 5),
                "private",
                round(info["private"], 5),
                "disagreement",
                info["first_mismatch"],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        records.append(record)
    report = {
        "cfg": asdict(cfg),
        "seeds": list(seeds),
        "strict": strict,
        **summarize(records, cases),
    }
    if (
        tuple(seeds) == SEEDS
        and cfg == (STRICT if strict else BASE)
        and search == SEARCH
    ):
        path = out / "summary.json"
        if audit:
            if load(path) != report:
                raise ValueError("Summary differs from measured arenas")
        else:
            save(path, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("runs/grazing"))
    p.add_argument("--out", type=Path, default=Path("runs/grazing-eval"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--strict", action="store_true")
    args = vars(p.parse_args())
    study(cfg=STRICT if args["strict"] else BASE, **args)
