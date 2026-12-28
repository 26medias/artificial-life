"""Do trained residents travel together and respond to another body's motion?"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.analysis.neighbors import Travel, movement_totals
from alife.analysis.optics import recast_material
from alife.core import gather, select
from alife.experiments import evaluate_residents as ev
from alife.experiments import residents as r
from alife.experiments.archive import load, save
from alife.spatial import normalize

BASE = ev.c.BASE
GROUP = r.GROUP
ROOT = Path("results/residents/policies")
BOOT = 172151
ARMS = {
    "visible": ("visible", "visible"),
    "dark": ("visible", "dark"),
    "transparent": ("visible", "transparent"),
    "alone": ("transfer", "visible"),
    "alone_transparent": ("transfer", "transparent"),
}
RULE = Travel(0.65, 2 * BASE.radius, BASE.life.mature, 12, 6 * BASE.thrust, 0.8)


@dataclass(frozen=True)
class Design:
    worlds: int = 128
    steps: int = 384
    start: int = 32
    stride: int = 16
    seed: int = 172031

    def __post_init__(self):
        if (
            min(self.worlds, self.stride) < 1
            or self.start < 3
            or self.steps - self.start < RULE.window
        ):
            raise ValueError("Leave time for history and at least one travel window")


DEFAULT = Design()


def nearest(pop, old, *, cfg=BASE, rule=RULE):
    """Find a moving nearest adult. Closer stationary adults block eligibility."""
    pos = pop.body["position"]
    adult = pop.alive & (pop.age >= rule.mature)
    delta = cfg.box.displacement(pos[:, None] - pos[:, :, None])
    peers = adult[:, None] & (pop.uid[:, None] != pop.uid[:, :, None])
    distance, index = delta.norm(dim=-1).masked_fill(~peers, torch.inf).min(-1)
    center = gather(pos, index)
    bearing = normalize(cfg.box.displacement(center - pos))
    step = cfg.box.displacement(center - gather(old.body["position"], index))
    valid = (
        adult
        & (distance > 0)
        & (distance < rule.radius)
        & (step.norm(dim=-1) >= 0.5 * cfg.thrust)
        & (pop.uid == old.uid)
        & gather(pop.uid == old.uid, index)
    )
    return valid, index, center, bearing, normalize(step)


def reflected(eye, previous, target, center):
    """Each viewer gets its own scene with the earlier target position mirrored."""
    position = gather(previous.groups[GROUP].body["position"], target)
    offset = eye.box.displacement(center - position)
    location = eye.box.move(center, offset)[0]
    return recast_material(eye, previous, GROUP, target=target, location=location)


def probe(spec, state, record, past):
    """Read a single branch of the motor. Leave actual observations and choices intact."""
    pop = state.groups[GROUP]
    valid, index, center, bearing, unit = nearest(pop, past[0].groups[GROUP])
    old = pop.memory["panoramas"]
    if len(past) != old.shape[2] or len(state.groups) != 1:
        raise ValueError(
            "Expected a complete recent history of the resident population"
        )
    true = torch.stack([recast_material(spec.sensor, s, GROUP) for s in past], 2)
    reverse = torch.stack([reflected(spec.sensor, s, index, center) for s in past], 2)
    memory = {**pop.memory, "panoramas": select(valid, reverse, old)}
    changed = spec.controller.step(record.observations, memory, pop.genes)
    factual = record.signals["logits"].softmax(-1)
    alternative = changed.signals["logits"].softmax(-1)
    diff = factual - alternative
    move = diff @ spec.body.directions
    tangent = unit - (unit * bearing).sum(-1, keepdim=True) * bearing
    mismatch = (true != old).any((-1, -2, -3))
    seen = (reverse != old).any((-1, -2, -3))
    flip = factual.argmax(-1) != alternative.argmax(-1)
    effect = 0.5 * diff.abs().sum(-1)
    return {
        "probes": valid.sum(-1),
        "mismatch": (mismatch & valid).sum(-1),
        "seen": (seen & valid).sum(-1),
        "flip": (flip & valid).sum(-1),
        "unseen_change": ((effect != 0) & valid & ~seen).sum(-1),
        **{
            k: (valid * x).sum(-1, dtype=torch.float64)
            for k, x in {
                "tv": effect,
                "projected": (move * unit).sum(-1),
                "lateral": (move * tangent).sum(-1),
            }.items()
        },
    }


@torch.inference_mode()
def run(brain, optics, seed, design=DEFAULT, *, device="cpu", probes=True):
    engine = r.build(brain, optics).to(device)
    spec = engine.groups[GROUP]
    state = engine.start(design.worlds, seed=seed)
    past = deque(maxlen=3)
    log = []
    totals = {}
    for tick in range(design.steps):
        pop = state.groups[GROUP]
        result = engine(state)
        record = result.records[GROUP]
        gain, harm = record.events["touch"].unbind(-1)
        events = {
            k: v.sum(1)
            for k, v in {
                "resident_ticks": pop.alive,
                "births": record.newborn,
                "deaths": record.died,
                "moves": record.events["effort"],
                "gain": gain,
                "harm": harm,
            }.items()
        }
        if tick >= design.start:
            log.append(
                (pop.body["position"], record.intents["velocity"], pop.uid, pop.age)
            )
            if probes and (tick - design.start) % design.stride == 0:
                events.update(probe(spec, state, record, past))
        for k, v in events.items():
            totals[k] = totals.get(k, 0) + v
        past.append(state)
        state = result.state
    size = state.groups[GROUP].size
    totals["size"] = size
    totals["extinct"] = (size == 0).long()
    history = [torch.stack(items) for items in zip(*log, strict=True)]
    totals.update(movement_totals(BASE.box, *history, RULE))
    return {k: v.tolist() for k, v in totals.items()}


LIFE = (
    "resident_ticks",
    "births",
    "deaths",
    "moves",
    "gain",
    "harm",
    "size",
    "extinct",
)
PROBE = (
    "probes",
    "mismatch",
    "seen",
    "flip",
    "unseen_change",
    "tv",
    "projected",
    "lateral",
)
TRAVEL = (
    "adults",
    "movers",
    "has_peer",
    "distance",
    "pairs",
    "near",
    "overlap",
    "local",
    "aligned",
    "permuted",
    "pair_windows",
    "pair_worlds",
    "trio_windows",
    "trio_worlds",
)
REAL = ("aligned", "permuted", "distance", "tv", "projected", "lateral")


def inspect(row, optics, design=DEFAULT):
    """Audit per-world counts before pooling qualified pairs and probes."""
    if set(row) != set(LIFE + PROBE + TRAVEL) or optics not in r.OPTICS:
        raise ValueError("Missing outcomes or unknown optics")
    x = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in row.items()}
    for k, v in x.items():
        if v.shape != (design.worlds,) or not v.isfinite().all():
            raise ValueError("Expected finite per-world totals")
        if k not in REAL and ((v < 0).any() or not torch.equal(v, v.round())):
            raise ValueError("Invalid count")
    pop = r.DEFAULT.population
    steps = design.steps - design.start
    capacity = pop.capacity
    windows = steps + 1 - RULE.window
    probes = len(range(design.start, design.steps, design.stride))
    for name, bound in {
        "size": capacity,
        "resident_ticks": capacity * design.steps,
        "moves": x["resident_ticks"],
        "deaths": x["resident_ticks"],
        "births": x["resident_ticks"],
        "adults": x["resident_ticks"],
        "movers": x["adults"].minimum(x["moves"]),
        "has_peer": x["adults"],
        "pairs": x["has_peer"] * (capacity - 1),
        "near": x["pairs"],
        "overlap": x["near"],
        "local": x["near"].minimum(x["movers"] * (capacity - 1)),
        "aligned": x["local"] + 1e-6,
        "permuted": x["local"] + 1e-6,
        "pair_windows": windows,
        "trio_windows": x["pair_windows"],
        "probes": probes * capacity,
        "mismatch": 0,
        "unseen_change": 0,
        "seen": 0 if optics == "transparent" else x["probes"],
        "flip": x["seen"],
        "tv": x["seen"] + 1e-6,
        "projected": 2 * x["tv"] + 1e-6,
        "lateral": 2 * x["tv"] + 1e-6,
    }.items():
        if (x[name].abs() > bound).any():
            raise ValueError("Inconsistent total for " + name)
    if (
        not torch.equal(x["size"], pop.founders + x["births"] - x["deaths"])
        or not torch.equal(x["extinct"].bool(), x["size"] == 0)
        or (x["extinct"] > 1).any()
        or (x["resident_ticks"] < pop.founders).any()
        or (x["distance"] < 0).any()
        or (x["tv"] < 0).any()
        or (x["tv"][x["seen"] == 0] != 0).any()
        or any((x[k] % 2 != 0).any() for k in ("pairs", "near", "local", "overlap"))
        or any(
            not torch.equal(x[k + "_worlds"], (x[k + "_windows"] > 0).double())
            for k in ("pair", "trio")
        )
    ):
        raise ValueError("Invalid population, optics or movement ledger")
    totals = {k: float(v.sum()) for k, v in x.items()}
    if min(totals[k] for k in ("local", "has_peer", "adults", "pairs", "probes")) <= 0:
        raise ValueError("Too few observations to estimate movement or steering")
    metrics = {
        k: totals[k] / design.worlds
        for k in LIFE + ("pair_windows", "trio_windows", "pair_worlds", "trio_worlds")
    }
    metrics.update(
        {
            "adjacent": totals["near"] / totals["pairs"],
            "overlap": totals["overlap"] / totals["pairs"],
            "nearest": totals["distance"] / totals["has_peer"],
            "moving": totals["movers"] / totals["adults"],
            "alignment": totals["aligned"] / totals["local"],
            "chance": totals["permuted"] / totals["local"],
            "excess": (totals["aligned"] - totals["permuted"]) / totals["local"],
            **{
                k: totals[k] / totals["probes"]
                for k in ("tv", "lateral", "projected", "flip", "seen")
            },
        }
    )
    return {"metrics": metrics, "totals": totals}


def summary(fits, *, repeats=32768):
    if set(fits) != set(r.SEEDS) or any(set(arm) != set(ARMS) for arm in fits.values()):
        raise ValueError("Expected every actor and every optical condition")
    names = list(fits[r.SEEDS[0]]["visible"]["metrics"])
    data = {
        arm: torch.tensor(
            [[fits[seed][arm]["metrics"][k] for k in names] for seed in r.SEEDS[1:]],
            dtype=torch.float64,
        )
        for arm in ARMS
    }
    contrasts = {
        "visibility": data["visible"] - data["transparent"],
        "reflectance": data["visible"] - data["dark"],
        "occlusion": data["dark"] - data["transparent"],
        "practice": data["visible"] - data["alone"],
        "before": data["alone"] - data["alone_transparent"],
    }
    contrasts["interaction"] = contrasts["visibility"] - contrasts["before"]
    intervals = paired_curves({**data, **contrasts}, seed=BOOT, repeats=repeats)
    estimates = intervals.pop("estimates")
    return {
        "starts": list(r.SEEDS),
        "fits": {str(k): v for k, v in fits.items()},
        "main": {
            **intervals,
            "estimates": {
                arm: {
                    name: {k: v[j] for k, v in row.items()}
                    for j, name in enumerate(names)
                }
                for arm, row in estimates.items()
            },
        },
    }


def study(
    out,
    device="cpu",
    *,
    root=ROOT,
    source=ev.c.ROOT,
    design=DEFAULT,
    seeds=r.SEEDS,
    resume=False,
    audit=False,
    reproduce=False,
):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(r.SEEDS):
        raise ValueError("Use distinct trained actors")
    fits = {}
    for seed in seeds:
        world_seed = design.seed + r.SEEDS.index(seed)
        brains, hashes = ev.models(
            root, source, seed, ("visible", "transfer"), "cpu" if audit else device
        )
        fits[seed] = {}
        for arm, (actor, optics) in ARMS.items():
            start = monotonic()
            settings = {
                "actor": actor,
                "optics": optics,
                "seed": seed,
                "policy": hashes[actor],
                "world_seed": world_seed,
                "design": asdict(design),
                "habitat": asdict(BASE),
                "population": asdict(r.DEFAULT.population),
                "travel": asdict(RULE),
            }
            path = out / f"{arm}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                data = load(path)
                if data["settings"] != settings:
                    raise ValueError("Policy or experiment settings changed")
            if not reuse or reproduce:
                row = run(brains[actor], optics, world_seed, design, device=device)
                if reproduce and row != data["worlds"]:
                    raise ValueError("Replayed worlds differ")
                data = {
                    "settings": settings,
                    "torch": str(torch.__version__),
                    "device": str(device),
                    "worlds": row,
                }
            fit = inspect(data["worlds"], optics, design)
            if not reuse:
                save(path, data)
            fits[seed][arm] = fit
            print(
                seed,
                arm,
                *(
                    f"{k}={fit['metrics'][k]:.5f}"
                    for k in (
                        "excess",
                        "trio_worlds",
                        "lateral",
                        "tv",
                        "resident_ticks",
                    )
                ),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    if tuple(seeds) == r.SEEDS and design == DEFAULT:
        path = out / "summary.json"
        report = summary(fits)
        if audit or reproduce:
            if load(path) != report:
                raise ValueError("Summary differs from individual worlds")
        else:
            save(path, report)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=ev.c.ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/neighbors"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=r.SEEDS)
    mode = p.add_mutually_exclusive_group()
    for option in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
