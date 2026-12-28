"""Compete in the same world with inherited steering, energy and local births."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Engine, Genome, Organism
from alife.experiments.archive import load, save
from alife.experiments.grazing import (
    ARENA,
    GROUND,
    LAYER,
    SEARCH,
    SEEDS,
    path_for,
    policy,
    validate,
)
from alife.habitats.succession import AgingGrazer, InheritedEye, Life, Succession

LIFE = Life()
LIMITS = ("ordinary", "limited")
TYPES = ("both", "ground", "mixed")
SCHEDULE = (192, 384, 768, 1536, 2304)
BOOT = 151073


@dataclass(frozen=True)
class Design:
    worlds: int = 128
    seed: int = 151031
    schedule: tuple[int, ...] = SCHEDULE

    def __post_init__(self):
        if (
            self.worlds < 1
            or not self.schedule
            or min(self.schedule) < 1
            or tuple(sorted(set(self.schedule))) != self.schedule
        ):
            raise ValueError("Use increasing positive checkpoints")


BASE = Design()


class Lineages(Genome):
    """Two clonal founder types randomly interleaved in the same population."""

    def __init__(self, first, second, n, life, *, swap=False):
        super().__init__()
        if type(n) is not int or not 0 <= n <= life.founders:
            raise ValueError("Invalid number of founders of the first type")
        self.n = n
        self.swap = swap
        self.life = life
        self.register_buffer("steering", torch.stack([second[0], first[0]]))
        self.register_buffer(
            "sight", torch.tensor([second[1], first[1]], dtype=torch.bool)
        )

    def founders(self, layout, rng):
        ranks = rng.fork("types").uniform(layout.worlds, self.life.founders).argsort(1)
        label = layout.zeros(dtype=torch.bool)
        label[:, : self.life.founders] = (ranks < self.n) ^ self.swap
        which = label.long()
        return {
            "label": label,
            "steering": self.steering[which],
            "sighted": self.sight[which],
            "family": torch.arange(layout.slots, device=layout.device).expand(
                layout.shape
            ),
        }

    def inherit(self, parents, rng):
        return dict(parents)


def community(
    first,
    second,
    n,
    *,
    device="cpu",
    life=LIFE,
    ground=GROUND,
    cover=LAYER,
    arena=ARENA,
    limited=False,
):
    arena = replace(arena, count=life.capacity)
    controller = policy(arena)
    if any(
        w.shape != (controller.dimensions,) or not torch.isfinite(w).all()
        for w, _ in (first, second)
    ):
        raise ValueError("Use a complete controller of the correct dimension")
    organism = Organism(
        life.capacity,
        InheritedEye(arena, ground),
        controller,
        AgingGrazer(arena, ground, life),
        Lineages(first, second, n, life),
    )
    return Engine(
        Succession(arena, ground, cover, life, limited=limited), {"cohort": organism}
    ).to(device)


def pair(root, seed):
    def fetch(k):
        return validate(load(path_for(root, k, seed)), SEARCH, k, seed)

    return (fetch("survival"), True), (fetch("ground"), False)


def treatment(policies, kind):
    a, b = policies
    if kind == "mixed":
        return a, b
    if kind == "both":
        return a, a
    if kind == "ground":
        return b, b
    raise ValueError("Unknown founder type")


def groups(pop):
    label = pop.genes["label"]
    return torch.stack([label, ~label], -1) & pop.alive[..., None]


def by_label(columns, mask):
    return (torch.stack(columns, -1)[:, :, None, :] * mask[..., None]).sum(1)


def pedigree(p):
    tags = groups(p)
    indices = p.genes["family"]
    sizes = torch.zeros((*p.uid.shape, 2), dtype=torch.long, device=p.uid.device)
    sizes.scatter_add_(1, indices[..., None].expand_as(tags), tags.long())
    generation = p.generation[..., None] * tags
    return {
        "count": tags.sum(1),
        "founders": (sizes > 0).sum(1),
        "largest": sizes.amax(1),
        "generation": generation.amax(1),
        "energy": (p.body["energy"].double()[..., None] * tags).sum(1),
    }


@torch.inference_mode()
def census(engine, cfg, seed, *, observe=None):
    """Cumulative events by inherited tag with a complete world-level budget."""
    state = engine.start(cfg.worlds, seed=seed)
    life = engine.habitat.life
    initial = state.groups["cohort"]
    labels = initial.genes["label"]
    reference = initial.genes["sighted"]
    start = pedigree(initial)
    n = initial.uid.shape[0]
    invalid = torch.zeros(n, dtype=torch.bool, device=state.device)
    counts = torch.zeros((n, 2, 5), dtype=torch.long, device=state.device)
    energy = torch.zeros((n, 2, 4), dtype=torch.float64, device=state.device)
    active = torch.zeros((n, 2), dtype=torch.long, device=state.device)
    totals = torch.zeros((n, 3), dtype=torch.long, device=state.device)
    renewal = torch.zeros(n, dtype=torch.float64, device=state.device)
    snapshots = []
    for tick in range(1, cfg.schedule[-1] + 1):
        before = state.groups["cohort"]
        old = groups(before)
        stock = state.fields["surface"][..., 0]
        renewal.add_(
            (1 - stock).sum((1, 2), dtype=torch.float64) * engine.habitat.cover.refill
        )
        result = engine(state)
        if observe is not None:
            observe(tick, state, result)
        state = result.state
        after = state.groups["cohort"]
        current = groups(after)
        record = result.records["cohort"]
        e = record.events
        bad = after.genes["label"] != labels.gather(1, after.genes["family"])
        bad |= after.genes["sighted"] != reference.gather(1, after.genes["family"])
        bad |= after.body["sighted"] != after.genes["sighted"]
        invalid |= (bad & after.alive).any(-1)
        births = (record.reproduced[..., None] & old).sum(1)
        invalid |= (births != (record.newborn[..., None] & current).sum(1)).any(-1)
        invalid |= (~before.alive.any(-1)) & after.alive.any(-1)
        counts.add_(
            by_label(
                [
                    record.reproduced,
                    record.died,
                    e["expired"],
                    e["eligible"],
                    before.alive,
                ],
                old,
            )
        )
        energy.add_(
            by_label(
                [e["received"], e["loss"], e["discarded"], e["returned"]], old
            ).double()
        )
        active.add_(current.any(1))
        size = after.size
        totals.add_(
            torch.stack([size > 0, size == life.capacity, current.any(1).all(-1)], -1)
        )
        if tick in cfg.schedule:
            # Verify the inherited parameters against the original family,
            # independently of its final tag and body type.
            index = after.genes["family"][..., None].expand_as(after.genes["steering"])
            different = (
                initial.genes["steering"].gather(1, index) != after.genes["steering"]
            ).any(-1)
            invalid |= (different & after.alive).any(1)
            surface = state.fields["surface"]
            snapshots.append(
                {
                    **pedigree(after),
                    "births": counts[..., 0].clone(),
                    "deaths": counts[..., 1].clone(),
                    "expired": counts[..., 2].clone(),
                    "requests": counts[..., 3].clone(),
                    "body_ticks": counts[..., 4].clone(),
                    "received": energy[..., 0].clone(),
                    "lost": energy[..., 1].clone(),
                    "discarded": energy[..., 2].clone(),
                    "returned": energy[..., 3].clone(),
                    "present": active.clone(),
                    "duration": totals[:, 0].clone(),
                    "full": totals[:, 1].clone(),
                    "together": totals[:, 2].clone(),
                    "renewed": renewal.clone(),
                    "stock": surface[..., 0].sum((1, 2), dtype=torch.float64),
                    "access": surface[..., 1].mean((1, 2), dtype=torch.float64),
                }
            )
    if invalid.any():
        raise RuntimeError("Changed lineage, phenotype, or revival after extinction")
    return {
        "initial": {k: x.tolist() for k, x in start.items()},
        "history": {
            k: torch.stack([r[k] for r in snapshots]).tolist() for k in snapshots[0]
        },
    }


TAGGED = (
    "count",
    "founders",
    "largest",
    "generation",
    "energy",
    "births",
    "deaths",
    "expired",
    "requests",
    "body_ticks",
    "received",
    "lost",
    "discarded",
    "returned",
    "present",
)
WORLD = ("duration", "full", "together", "renewed", "stock", "access")
COUNTS = (
    "count",
    "founders",
    "largest",
    "generation",
    "births",
    "deaths",
    "expired",
    "requests",
    "body_ticks",
    "present",
    "duration",
    "full",
    "together",
)


def inspect(data, cfg, life=LIFE, ground=GROUND, *, limited):
    clock = torch.tensor(cfg.schedule, dtype=torch.float64)[:, None]
    shape = (len(cfg.schedule), cfg.worlds)
    start = {
        k: torch.tensor(v, dtype=torch.float64) for k, v in data["initial"].items()
    }
    h = {k: torch.tensor(v, dtype=torch.float64) for k, v in data["history"].items()}
    if (
        set(h) != set(TAGGED + WORLD)
        or set(start) != set(TAGGED[:5])
        or any(v.shape != (*shape, 2) for k, v in h.items() if k in TAGGED)
        or any(v.shape != shape for k, v in h.items() if k in WORLD)
        or any(v.shape != (cfg.worlds, 2) for v in start.values())
        or any(
            not v.isfinite().all() or v.min() < -1e-7
            for v in (*h.values(), *start.values())
        )
        or any(not h[k].eq(h[k].round()).all() for k in COUNTS)
    ):
        raise ValueError("Invalid census measurements")
    if (
        not start["count"].sum(-1).eq(life.founders).all()
        or not start["founders"].eq(start["count"]).all()
        or not start["largest"].eq(start["count"].gt(0)).all()
        or start["generation"].any()
        or not torch.allclose(
            start["energy"], start["count"] * ground.reserve, atol=2e-6, rtol=0
        )
    ):
        raise ValueError("Incorrect founders or initial endowment")
    n = h["count"]
    # All identities include empty populations. No conditioning on survivors.
    if (
        not torch.equal(n, start["count"] + h["births"] - h["deaths"])
        or n.sum(-1).max() > life.capacity
        or (h["births"] > h["requests"]).any()
        or (h["expired"] > h["deaths"]).any()
        or (h["requests"] > h["body_ticks"]).any()
        or (h["body_ticks"].sum(-1) > clock * life.capacity).any()
        or (h["largest"] > n).any()
        or (h["founders"] > n).any()
        or (h["largest"] * h["founders"] < n).any()
        or (h["largest"] + h["founders"] > n + 1).any()
        or (h["founders"].diff(dim=0, prepend=start["founders"][None]) > 0).any()
        or (h["generation"] > h["births"]).any()
        or (h["energy"] > n * ground.capacity + 1e-5).any()
        or (h["received"] + h["returned"] > h["body_ticks"] * LAYER.rate + 1e-4).any()
        or (h["discarded"] > h["lost"] + 1e-5).any()
        or h["discarded" if limited else "returned"].any()
    ):
        raise ValueError("Inconsistent births, deaths or type budgets")
    if (
        any(
            (h[k].diff(dim=0) < -1e-6).any()
            for k in (*TAGGED[5:], "duration", "full", "renewed", "together")
        )
        or not torch.equal(h["duration"], h["present"].amax(-1))
        or not torch.equal(h["together"], h["present"].amin(-1))
        or (h["duration"] > clock).any()
        or (h["full"] > h["duration"]).any()
        or not torch.equal(h["present"] == clock[..., None], n > 0)
        or not torch.equal(
            h["present"][1:][n[:-1] == 0], h["present"][:-1][n[:-1] == 0]
        )
        or h["stock"].max() > ground.cells**2 + 1e-3
        or h["access"].max() > 1.00001
    ):
        raise ValueError("Inconsistent persistence or resource history")
    energy_error = (start["energy"] + h["received"] - h["lost"] - h["energy"]).abs()
    stock_error = (
        ground.cells**2 + h["renewed"] - h["received"].sum(-1) - h["stock"]
    ).abs()
    if energy_error.max() > 0.005 or stock_error.max() > 0.005:
        raise ValueError(
            f"Energy or mass balance failed {energy_error.max()} {stock_error.max()}"
        )
    rows = {
        "size": n.sum(-1),
        "active": n.sum(-1).gt(0),
        "tag_only": (n[..., 0] > 0) & (n[..., 1] == 0),
        "other_only": (n[..., 1] > 0) & (n[..., 0] == 0),
        "both_present": n.gt(0).all(-1),
        "max_generation": h["generation"].amax(-1),
        "energy_error": energy_error.amax(-1),
        "stock_error": stock_error,
        **{k: h[k] for k in WORLD},
    }
    for k in TAGGED:
        if k not in ("generation", "largest", "present"):
            rows[k] = h[k].sum(-1)
        rows["tag_" + k] = h[k][..., 0]
        rows["other_" + k] = h[k][..., 1]
    return {k: v.double().mean(1).tolist() for k, v in rows.items()}


def describe(records):
    """Intervals over independent training pairs, never repeated worlds."""
    values = {}
    for limit in LIMITS:
        for kind in TYPES:
            values[limit, kind] = {
                k: torch.tensor(
                    [r[limit][kind][k] for r in records], dtype=torch.float64
                )
                for k in records[0][limit][kind]
            }
    means = {
        limit: {
            kind: {k: v.mean(0).tolist() for k, v in values[limit, kind].items()}
            for kind in TYPES
        }
        for limit in LIMITS
    }
    contrasts = {}
    for name in (
        "duration",
        "active",
        "both_present",
        "size",
        "births",
        "expired",
        "stock",
    ):
        series = {}
        for limit in LIMITS:
            x, y, z = (values[limit, k][name] for k in TYPES)
            series[f"mixed-{limit}"] = z - (x + y) / 2
            series[f"vision-{limit}"] = x - y
        changes = [
            values["limited", k][name] - values["ordinary", k][name] for k in TYPES
        ]
        series["conserve"] = torch.stack(changes).mean(0)
        for key, change in zip(TYPES, changes, strict=True):
            series["conserve-" + key] = change
        contrasts[name] = paired_curves(series, seed=BOOT, repeats=32768)
    return {"means": means, "contrasts": contrasts}


def study(root, out, device, *, seeds=SEEDS, design=BASE, resume=False, audit=False):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct training pairs")
    clock = monotonic()
    records = []
    for seed in seeds:
        world_seed = design.seed + SEEDS.index(seed)
        policies = pair(root, seed)
        rows = {}
        for limit in LIMITS:
            rows[limit] = {}
            limited = limit == "limited"
            for kind in TYPES:
                a, b = treatment(policies, kind)
                settings = {
                    "worlds": design.worlds,
                    "seed": world_seed,
                    "fit": seed,
                    "schedule": list(design.schedule),
                    "kind": kind,
                    "limited": limited,
                    "life": asdict(LIFE),
                    "arena": asdict(replace(ARENA, count=LIFE.capacity)),
                    "cover": asdict(LAYER),
                    "ground": asdict(GROUND),
                    "weights": [a[0].tolist(), b[0].tolist()],
                    "eyes": [a[1], b[1]],
                }
                path = out / str(seed) / f"{limit}-{kind}.json.gz"
                cached = audit or (resume and path.exists())
                if cached:
                    saved = load(path)
                    if saved["settings"] != settings:
                        raise ValueError("Source or ecology changed")
                    raw = saved["data"]
                else:
                    sim = community(
                        a, b, LIFE.founders // 2, device=device, limited=limited
                    )
                    raw = census(sim, design, world_seed)
                summary = inspect(raw, design, limited=limited)
                if (
                    not torch.tensor(raw["initial"]["count"])
                    .eq(LIFE.founders // 2)
                    .all()
                ):
                    raise ValueError("Tags were not balanced")
                if not cached:
                    save(
                        path,
                        {
                            "settings": settings,
                            "data": raw,
                            "torch": str(torch.__version__),
                            "device": str(device),
                        },
                    )
                rows[limit][kind] = summary
                print(
                    seed,
                    limit,
                    kind,
                    "duration",
                    round(summary["duration"][-1], 2),
                    "present",
                    summary["active"][-1],
                    "both",
                    summary["both_present"][-1],
                    "seconds",
                    round(monotonic() - clock, 1),
                    flush=True,
                )
        records.append(rows)
    if tuple(seeds) == SEEDS and design == BASE:
        result = {
            "fits": records,
            "seeds": list(seeds),
            "pilot": records[0],
            "schedule": list(design.schedule),
            "main": describe(records[1:]),
        }
        if audit:
            if load(out / "summary.json") != result:
                raise ValueError("Summary disagrees with census histories")
        else:
            save(out / "summary.json", result)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/grazing"))
    p.add_argument("--out", type=Path, default=Path("runs/succession"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    study(**vars(p.parse_args()))
