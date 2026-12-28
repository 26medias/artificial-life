"""Does a single false movement spread through a group?"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from alife.analysis.apparent_turn import ApparentTurn, receivers, response
from alife.analysis.estimates import paired_curves
from alife.experiments import evaluate_pressures as e
from alife.experiments import pressures as p
from alife.experiments.archive import load, save

GROUP = e.GROUP
BOOT = 175551
ROOT = Path("results/pressures/policies")
OUT = Path("runs/apparent-turn")
KEYS = (*e.PRIMARY, "blanked")
SUBSETS = ("peers", "direct", "indirect", "source")
METRICS = ("signed", "magnitude")


@dataclass(frozen=True)
class Probe:
    worlds: int = 256
    seed: int = 175501
    source: int = 0
    angle: float = 0.30
    warmup: int = 96
    steps: tuple[int, ...] = (1, 2, 4, 8, 16, 32)

    def __post_init__(self):
        if (
            self.worlds < 1
            or self.warmup < 0
            or not 0 <= self.source < p.ARENA.count
            or not 0 < self.angle < math.pi / 2
            or self.steps != tuple(sorted(set(self.steps)))
            or not self.steps
            or self.steps[0] != 1
        ):
            raise ValueError(
                "Use valid source, worlds, warmup, angle and sorted horizons from one"
            )


def velocities(state):
    return state.groups[GROUP].body["velocity"]


def replace_weights(state, w):
    before = state.groups[GROUP]
    if before.memory or set(before.genes) != {"steering"}:
        raise ValueError("The common scene requires memoryless steering networks")
    pop = replace(before, genes={"steering": w.expand_as(before.genes["steering"])})
    return replace(state, groups={GROUP: pop})


def continuation(before, branches, sim, cfg):
    a, b = branches
    measurements = []
    for t in range(1, cfg.steps[-1] + 1):
        if t > 1:
            a, b = sim(a).state, sim(b).state
        if t in cfg.steps:
            measurements.append(
                response(before, velocities(a), velocities(b), cfg.source, cfg.angle)
            )
    return torch.stack(measurements)


@torch.inference_mode()
def evaluate(weights, cfg, device="cpu"):
    arena = replace(p.ARENA, lethal=False, threat=False)
    w = weights["both"][None].to(device)
    visible = p.g.build(w, arena=arena)
    hidden = p.g.build(w, arena=arena, eye="occluded")

    def twisted(sign):
        sim = p.g.build(w, arena=arena)
        sim.groups[GROUP].sensor.eye = ApparentTurn(
            arena, cfg.source, sign * cfg.angle
        ).to(device)
        return sim

    plus, minus = twisted(1), twisted(-1)
    state = visible.start(cfg.worlds, seed=cfg.seed)
    for _ in range(cfg.warmup):
        state = visible(state).state
    before = velocities(state)
    signals = {}
    reference = None
    for key in e.PRIMARY:
        current = replace_weights(state, weights[key].to(device))
        a, b = plus(current), minus(current)
        hits = receivers(
            a.records[GROUP], b.records[GROUP], cfg.source, arena.speed, cfg.angle
        )
        if reference is None:
            reference = (a, b, hits)
        else:
            for x, y in ((a, reference[0]), (b, reference[1])):
                other = y.records[GROUP].observations
                if any(
                    not torch.equal(value, other[k])
                    for k, value in x.records[GROUP].observations.items()
                ):
                    raise ValueError("The test scenes diverged")
        if key == "both":
            branches = (a.state, b.state)
            signals[key] = continuation(before, branches, visible, cfg)
            signals["blanked"] = continuation(before, branches, hidden, cfg)
        else:
            signals[key] = response(
                before, velocities(a.state), velocities(b.state), cfg.source, cfg.angle
            )[None]
    return {
        "hits": reference[2].tolist(),
        "responses": {k: v.tolist() for k, v in signals.items()},
    }


def inspect(data, cfg):
    hits = torch.tensor(data["hits"])
    n = p.ARENA.count
    if (
        hits.shape != (cfg.worlds, n)
        or hits.dtype != torch.long
        or hits.min() < 0
        or hits.max() > p.ARENA.rays
        or hits[:, cfg.source].any()
        or set(data["responses"]) != set(KEYS)
    ):
        raise ValueError("Invalid receivers or policy comparisons")
    source = (torch.arange(n) == cfg.source).expand_as(hits)
    groups = {
        "peers": ~source,
        "source": source,
        "direct": hits > 0,
        "indirect": (hits == 0) & ~source,
    }
    rows = {}
    for key, raw in data["responses"].items():
        v = torch.tensor(raw, dtype=torch.float64)
        count = len(cfg.steps) if key in ("both", "blanked") else 1
        if (
            v.shape != (count, cfg.worlds, n, 2)
            or not v.isfinite().all()
            or (v[..., 0].abs() > v[..., 1] + 1e-6).any()
            or v[..., 1].min() < 0
            or v[..., 1].max() > 1 / math.sin(cfg.angle) + 1e-6
            or v[0, hits == 0].any()
        ):
            raise ValueError(
                "Invalid response or instant propagation to an unseen body"
            )
        for group, mask in groups.items():
            if mask.any():
                signed, magnitude = v[:, mask, :].mean(1).unbind(-1)
                rows[f"{key}.{group}.signed"] = signed.tolist()
                rows[f"{key}.{group}.magnitude"] = magnitude.tolist()
    if data["responses"]["both"][0] != data["responses"]["blanked"][0]:
        raise ValueError("Identical initial interventions required")
    return {
        "metrics": rows,
        "counts": {g: int(mask.sum()) for g, mask in groups.items()},
        "empty": int((hits == 0).all(1).sum()),
    }


def summarize(records, *, repeats=32768):
    if set(records) != set(p.SEEDS):
        raise ValueError("All eight paired searches required")
    metrics = [records[s]["metrics"] for s in p.SEEDS[2:]]
    names = {f"{k}.{group}.{m}" for k in KEYS for group in SUBSETS for m in METRICS}
    if any(set(r) != names for r in metrics):
        raise ValueError("The follow-up requires both exposed and unexposed peers")
    x = {
        name: torch.tensor([r[name] for r in metrics], dtype=torch.float64)
        for name in sorted(names)
    }
    comparisons = dict(x)
    for group in SUBSETS:
        for m in METRICS:
            suffix = f".{group}.{m}"
            both = x["both" + suffix]
            for key in ("capture", "starve", "blanked"):
                y = x[key + suffix]
                comparisons["both-" + key + suffix] = both[:, : y.shape[1]] - y
    return {
        "seeds": list(p.SEEDS),
        "followup": list(p.SEEDS[2:]),
        "fits": {str(k): v for k, v in records.items()},
        "intervals": paired_curves(comparisons, seed=BOOT, repeats=repeats),
    }


def study(
    root=ROOT,
    out=OUT,
    device="cpu",
    *,
    seeds=p.SEEDS,
    base=Probe(),
    resume=False,
    reproduce=False,
    audit=False,
    repeats=32768,
):
    if (
        not seeds
        or set(seeds) - set(p.SEEDS)
        or len(set(seeds)) != len(seeds)
        or sum((audit, reproduce, resume)) > 1
    ):
        raise ValueError("Choose distinct training seeds and one run mode")
    records = {}
    for seed in seeds:
        cfg = replace(base, seed=base.seed + p.SEEDS.index(seed))
        path = out / f"turn-{seed}.json.gz"
        weights, _, hashes = e.controllers(seed, root)
        settings = {
            "seed": seed,
            "probe": {**asdict(cfg), "steps": list(cfg.steps)},
            "hashes": hashes,
            "arena": asdict(replace(p.ARENA, threat=False, lethal=False)),
            "ground": asdict(p.g.GROUND),
            "cover": asdict(p.g.LAYER),
        }
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            data = load(path)
            if data["settings"] != settings:
                raise ValueError("Changed steering networks, scene or intervention")
        if not reuse or reproduce:
            raw = evaluate(weights, cfg, device)
            if reproduce and raw != data["results"]:
                raise ValueError("Different exposure or propagation")
            data = {
                "settings": settings,
                "results": raw,
                "device": str(device),
                "torch": str(torch.__version__),
            }
        row = inspect(data["results"], cfg)
        records[seed] = row
        if not reuse:
            save(path, data)
        print(
            seed,
            row["counts"],
            row["empty"],
            *(round(row["metrics"][k + ".peers.signed"][0], 5) for k in e.PRIMARY),
            "trajectory",
            *[round(v, 5) for v in row["metrics"]["both.peers.signed"]],
            flush=True,
        )
    if set(seeds) == set(p.SEEDS):
        summary = summarize(records, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != summary:
                raise ValueError("Inconsistent summary")
        else:
            save(path, summary)
        return summary
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=p.SEEDS)
    mode = parser.add_mutually_exclusive_group()
    for option in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
