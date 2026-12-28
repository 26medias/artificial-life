"""Compete for the same drifting surfaces with two inheritable visual controllers."""

from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Engine, Genome, Organism
from alife.experiments import escape
from alife.experiments.archive import load, save
from alife.habitats.commons import Commons, Community, LivingMotor
from alife.habitats.retina import CommunityEye
from alife.neural.variants import InheritedPair

ROOT = Path("results/escape/policies")
BASE = Commons(side=5, rays=64, reach=2.2, fast=0.15, cost=0.016, upkeep=0)
MIXED = ("mixed", "complement")
MUTED = ("no_motion", "no_binding")
TYPES = (*MIXED, *escape.MODES, *MUTED)
BOOT = 162151
COUNTS = (
    "resident_ticks",
    "births",
    "deaths",
    "effort",
    "gain",
    "harm",
    "missed",
    "starved",
    "injured",
    "expired",
)


class Clones(Genome):
    """Interleave equal numbers of two founders in one shared population."""

    def __init__(self, count, *, complement=False):
        super().__init__()
        if type(count) is not int or count < 2 or count % 2:
            raise ValueError("Use two equal groups of founders")
        self.count = count
        self.complement = complement

    def founders(self, layout, rng):
        if self.count > layout.slots:
            raise ValueError("More founders than available slots")
        label = layout.zeros(dtype=torch.bool)
        order = rng.fork("labels").uniform(layout.worlds, self.count).argsort(dim=1)
        label[:, : self.count] = (order < self.count // 2) ^ self.complement
        return {"variant": label}

    def inherit(self, parents, rng):
        return dict(parents)


@dataclass(frozen=True)
class Population:
    founders: int = 8
    capacity: int = 16

    def __post_init__(self):
        if self.founders < 2 or self.founders % 2 or self.founders > self.capacity:
            raise ValueError("Use equal groups of founders within the population limit")


def assemble(
    controllers, cfg=BASE, kind="mixed", population=Population(), *, debug=False
):
    if kind not in TYPES:
        raise ValueError("Unknown competition")
    if any(
        brain.spec.rays != cfg.rays or brain.spec.channels != cfg.channels
        for brain in controllers.values()
    ):
        raise ValueError("The inherited eyes must fit the new body's receptors")
    if kind in MUTED:
        single = deepcopy(controllers["history"])
        single.intervention = kind
        brain = InheritedPair(single)
    elif kind in escape.MODES:
        brain = InheritedPair(controllers[kind])
    else:
        brain = InheritedPair(controllers["history"], controllers["snapshot"])
    genome = Clones(population.founders, complement=kind == "complement")
    world = Community(cfg, {"residents": population.founders})
    organism = Organism(
        population.capacity, CommunityEye(cfg), brain, LivingMotor(cfg), genome
    )
    return Engine(world, {"residents": organism}, debug=debug)


def models(root, seed, device="cpu"):
    return {mode: escape.read(root, mode, seed, device=device) for mode in escape.MODES}


@dataclass(frozen=True)
class Design:
    worlds: int = 128
    population: Population = Population()
    seed: int = 162031
    schedule: tuple[int, ...] = (125, 250, 500, 1000)
    cheaper: float = 0.004

    def __post_init__(self):
        if (
            self.worlds < 1
            or not self.schedule
            or tuple(sorted(set(self.schedule))) != self.schedule
            or self.schedule[0] < 1
            or not 0 <= self.cheaper < BASE.cost
        ):
            raise ValueError(
                "Use a positive number of worlds and increasing census times"
            )


DEFAULT = Design()


def trials(design):
    return {
        **{name: (name, BASE) for name in TYPES},
        **{
            f"cheap_{name}": (name, replace(BASE, cost=design.cheaper))
            for name in MIXED
        },
    }


def groups(pop):
    label = pop.genes["variant"]
    return torch.stack((label, ~label), -1) & pop.alive.unsqueeze(-1)


@torch.inference_mode()
def measure(
    sim,
    seed,
    design,
    *,
    empty_at_birth=("occupied", "pool", "working", "weights", "panoramas"),
    observe=None,
):
    """Audit competing lineages, with optional read-only transition measurements."""
    state = sim.start(design.worlds, seed=seed)
    layout = (design.worlds, 2)
    census = []
    founders = state.groups["residents"].genes["variant"][
        :, : design.population.founders
    ]
    live = groups(state.groups["residents"])
    counters = torch.zeros(
        (*layout, len(COUNTS)), dtype=torch.int64, device=state.device
    )
    occupied = torch.zeros(layout, dtype=torch.long, device=state.device)
    coexist = torch.zeros(design.worlds, dtype=torch.long, device=state.device)
    lost = torch.zeros(layout, dtype=torch.float64, device=state.device)
    invalid = torch.zeros_like(coexist, dtype=torch.bool)
    for tick in range(1, design.schedule[-1] + 1):
        old = state.groups["residents"]
        result = sim(state)
        state = result.state
        rec = result.records["residents"]
        new = state.groups["residents"]
        e = rec.events
        occupied += live.any(1)
        coexist += live.any(1).all(-1)
        activity = torch.stack(
            (
                old.alive,
                rec.reproduced,
                rec.died,
                e["effort"],
                *e["touch"].unbind(-1),
                e["missed"],
                e["starved"],
                e["injured"],
                e["expired"],
            ),
            -1,
        ).long()
        counters += (live.unsqueeze(-1) * activity.unsqueeze(-2)).sum(1)
        lost += (live * e["lost"].double().unsqueeze(-1)).sum(1)
        live = groups(new)
        # Parent identities, newborn physiology and association stores are
        # observer checks. The controls have no access to these comparisons.
        parent = (
            new.parent.unsqueeze(-1) == old.uid.unsqueeze(-2)
        ) & rec.reproduced.unsqueeze(-2)
        same = parent & (
            new.genes["variant"].unsqueeze(-1) == old.genes["variant"].unsqueeze(-2)
        )
        invalid |= (rec.newborn & ~same.any(-1)).any(-1)
        invalid |= rec.newborn.sum(1) != rec.reproduced.sum(1)
        carried = torch.zeros_like(rec.newborn)
        for name in empty_at_birth:
            carried |= new.memory[name].reshape(*rec.newborn.shape, -1).ne(0).any(-1)
        invalid |= (carried & rec.newborn).any(-1)
        if observe is not None:
            observe(tick - 1, old, rec, new)
        if tick in design.schedule:
            census.append(
                {
                    "counts": counters.clone(),
                    "size": live.sum(1),
                    "occupied": occupied.clone(),
                    "coexist": coexist.clone(),
                    "lost": lost.clone(),
                    "balance": (new.body["balance"].double().unsqueeze(-1) * live).sum(
                        1
                    ),
                }
            )
    if invalid.any():
        raise ValueError("A newborn received private state or the wrong inherited type")
    return {
        "founders": founders.cpu().tolist(),
        **{k: torch.stack([h[k] for h in census]).cpu().tolist() for k in census[0]},
    }


def inspect(raw, design):
    """Rebuild counts by inherited label, including extinct lineages."""
    shape = (len(design.schedule), design.worlds, 2)
    membership = torch.tensor(raw["founders"])
    population = design.population
    if (
        membership.shape != (design.worlds, population.founders)
        or membership.dtype != torch.bool
        or (membership.sum(1) != population.founders // 2).any()
    ):
        raise ValueError("Unequal founder types")
    expected = {
        "size": shape,
        "counts": (*shape, len(COUNTS)),
        "occupied": shape,
        "coexist": shape[:2],
        "lost": shape,
        "balance": shape,
    }
    if set(raw) != {"founders", *expected}:
        raise ValueError("Missing population or budget data")
    h = {k: torch.tensor(raw[k], dtype=torch.float64) for k in expected}
    for name, value in h.items():
        if (
            value.shape != expected[name]
            or not value.isfinite().all()
            or value.min() < 0
            or (
                name not in ("lost", "balance")
                and not torch.equal(value, value.round())
            )
            or (name not in ("size", "balance") and (value.diff(dim=0) < 0).any())
        ):
            raise ValueError(f"Invalid {name} at census")
    q = dict(zip(COUNTS, h["counts"].unbind(-1), strict=True))
    ticks = torch.tensor(design.schedule, dtype=torch.float64).view(-1, 1, 1)
    size = h["size"]
    occupied = h["occupied"]
    coexist = h["coexist"]
    duration = occupied.sum(-1) - coexist
    life = q["resident_ticks"]
    if (
        not torch.equal(size, population.founders // 2 + q["births"] - q["deaths"])
        or (size.sum(-1) > population.capacity).any()
        or (size.gt(0).double().diff(dim=0) > 0).any()
        or (life.sum(-1) > ticks[..., 0] * population.capacity).any()
        or (occupied > ticks).any()
        or (coexist > occupied.amin(-1)).any()
        or (duration > ticks[..., 0]).any()
        or (life < occupied).any()
        or (life > population.capacity * occupied).any()
        or (size.gt(0) & occupied.ne(ticks)).any()
        or (life[0] < population.founders // 2).any()
        or any((q[k] > life).any() for k in ("births", "deaths", "effort"))
        or (q["deaths"] > q["starved"] + q["injured"] + q["expired"]).any()
        or any((q[k] > q["deaths"]).any() for k in ("starved", "injured", "expired"))
        or ((q["gain"] + q["harm"]).sum(-1) > BASE.surfaces * ticks[..., 0]).any()
        or (h["balance"] > BASE.life.capacity * size).any()
    ):
        raise ValueError(
            "Inconsistent birth, death, movement or coexistence accounting"
        )
    residual = (
        population.founders / 2 * BASE.life.founder_energy
        + q["gain"]
        - h["balance"]
        - h["lost"]
    ).abs()
    if residual.max() > 0.002:
        raise ValueError("Energy unaccounted for in a lineage")
    both = size.gt(0).all(-1)
    neither = size.eq(0).all(-1)

    def mean(v):
        return v.double().mean(1).tolist()

    metrics = {k: mean(v.sum(-1)) for k, v in {**q, "size": size}.items()}
    metrics.update(
        duration=mean(duration),
        coexist=mean(coexist),
        both=mean(both),
        extinct=mean(neither),
        advantage=mean((life[..., 0] - life[..., 1]) / life.sum(-1)),
    )
    for i, label in enumerate(("first", "second")):
        metrics[label + ".only"] = mean((size[..., i] > 0) & ~both)
        for k, v in {**q, "size": size, "occupied": occupied}.items():
            metrics[f"{label}.{k}"] = mean(v[..., i])
    return {"means": metrics, "energy_error": residual.max().item()}


def combine(raw, design):
    if set(raw) != set(trials(design)):
        raise ValueError("Incomplete treatment set")
    results = {k: inspect(v, design) for k, v in raw.items()}
    membership = torch.tensor(raw["mixed"]["founders"])
    for k, v in raw.items():
        expected = ~membership if k.endswith("complement") else membership
        if not torch.equal(torch.tensor(v["founders"]), expected):
            raise ValueError("Mismatched founder assignments")
    for price, prefix in (("training", ""), ("cheap", "cheap_")):
        left, right = [results[prefix + k]["means"] for k in MIXED]
        results[price] = {
            "means": {
                k: [(a + b) / 2 for a, b in zip(left[k], right[k], strict=True)]
                for k in left
            }
        }
    return results


def summarize(fits):
    means = {}
    values = {}
    for case in fits[0]:
        means[case] = {}
        for name in fits[0][case]["means"]:
            v = torch.tensor(
                [r[case]["means"][name] for r in fits], dtype=torch.float64
            )
            values[f"{case}.{name}"] = v
            means[case][name] = v.mean(0).tolist()
    contrasts = {
        f"{name}.advantage": values[f"{name}.advantage"]
        for name in ("training", "cheap", *escape.MODES)
    }
    contrasts["price"] = contrasts["training.advantage"] - contrasts["cheap.advantage"]
    for name in (
        "resident_ticks",
        "size",
        "gain",
        "harm",
        "effort",
        "births",
        "deaths",
        "missed",
        "occupied",
        "only",
    ):
        for case in ("training", "cheap"):
            contrasts[f"{case}.{name}"] = (
                values[f"{case}.first.{name}"] - values[f"{case}.second.{name}"]
            )
    for name in (
        "resident_ticks",
        "size",
        "gain",
        "harm",
        "effort",
        "births",
        "deaths",
        "duration",
        "extinct",
    ):
        for control in ("snapshot", *MUTED):
            contrasts[f"history_minus_{control}.{name}"] = (
                values[f"history.{name}"] - values[f"{control}.{name}"]
            )
    return {
        "means": means,
        "contrasts": paired_curves(contrasts, seed=BOOT, repeats=32768),
    }


def study(
    root,
    out,
    device="cpu",
    *,
    design=DEFAULT,
    seeds=escape.SEEDS,
    resume=False,
    audit=False,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct pairs of inherited controllers")
    rows = []
    for seed in seeds:
        world_seed = design.seed + escape.SEEDS.index(seed)
        digest = {
            mode: hashlib.sha256(
                (root / f"{mode}-{seed}.json.gz").read_bytes()
            ).hexdigest()
            for mode in escape.MODES
        }
        controllers = models(root, seed, "cpu" if audit else device)
        records = {}
        for name, (kind, config) in trials(design).items():
            path = out / f"{name}-{seed}.json.gz"
            clock = monotonic()
            settings = {
                "controllers": digest,
                "seed": seed,
                "world_seed": world_seed,
                "worlds": design.worlds,
                "population": asdict(design.population),
                "ticks": list(design.schedule),
                "name": name,
                "kind": kind,
                "habitat": asdict(config),
                "counts": list(COUNTS),
            }
            reuse = audit or (resume and path.exists())
            if reuse:
                data = load(path)
                if data["settings"] != settings:
                    raise ValueError("Controller, habitat or treatment mismatch")
            else:
                engine = assemble(controllers, config, kind, design.population).to(
                    device
                )
                data = {
                    "settings": settings,
                    "device": str(device),
                    "torch": str(torch.__version__),
                    "results": measure(engine, world_seed, design),
                }
            raw = data["results"]
            stats = inspect(raw, design)["means"]
            if not reuse:
                save(path, data)
            records[name] = raw
            print(
                seed,
                name,
                "advantage",
                round(stats["advantage"][-1], 4),
                "ticks",
                round(stats["resident_ticks"][-1], 1),
                "size",
                round(stats["size"][-1], 2),
                "extinct",
                round(stats["extinct"][-1], 4),
                "seconds",
                round(monotonic() - clock, 1),
                flush=True,
            )
        rows.append(combine(records, design))
    if tuple(seeds) == escape.SEEDS and design == DEFAULT:
        report = {
            "seeds": list(seeds),
            "ticks": list(design.schedule),
            "fits": rows,
            "pilot": rows[0],
            "main": summarize(rows[1:]),
        }
        path = out / "summary.json"
        if audit:
            if report != load(path):
                raise ValueError("Estimates differ from population outcomes")
        else:
            save(path, report)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/competition"))
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=escape.SEEDS, default=escape.SEEDS
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
