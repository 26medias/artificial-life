"""Selection on two inherited time scales of private memory in a changing habitat."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.demography import change, mean_living
from alife.analysis.estimates import paired_curves
from alife.core import Genome, select
from alife.experiments import anticipation as a
from alife.experiments.archive import load, save
from alife.habitats.seasons import Season, build
from alife.neural.revision import Retention

ROOT = Path("results/anticipation/policies")
BASE = Season()
TRAITS = ("records", "scores", "marker")
CHANGES = ("stable", "reverse", "switch")
EXPRESSIONS = ("active", "silent")
SEEDS = a.SEEDS
BOOT = 158073
SCALARS = (
    "births",
    "deaths",
    "expired",
    "starved",
    "injured",
    "gain",
    "harm",
    "alive_ticks",
    "missed",
    "full",
    "duration",
)
DECOMPOSITION = ("birth", "death", "transmission")


@dataclass(frozen=True)
class Design:
    worlds: int = 128
    founders: int = 9
    capacity: int = 18
    mutation: float = 0.2
    seed: int = 158031
    schedule: tuple[int, ...] = (128, 256, 512, 1024, 1536, 2048)

    def __post_init__(self):
        if (
            self.worlds < 1
            or not 2 <= self.founders <= self.capacity
            or not 0 <= self.mutation <= 1
            or not self.schedule
            or self.schedule[0] <= 0
            or tuple(sorted(set(self.schedule))) != self.schedule
        ):
            raise ValueError("Invalid design for a competing population")


DESIGN = Design()


class Persistence(Genome):
    """Independent shuffled retention values, a neutral marker and family IDs."""

    def __init__(self, *, levels=9, mutation=0.2, express=True):
        super().__init__()
        if levels < 2 or not 0 <= mutation <= 1:
            raise ValueError("Invalid retention inheritance")
        self.levels = levels
        self.mutation = mutation
        self.express = express

    def materialize(self, traits, families):
        live = (
            traits[..., :2] if self.express else torch.full_like(traits[..., :2], 0.5)
        )
        return {"traits": traits, "lineage": families, "retention": live}

    def founders(self, layout, rng):
        size = self.levels
        blocks = (layout.slots + size - 1) // size
        u = rng.fork("traits").uniform(
            layout.worlds, blocks, len(TRAITS), size, dtype=layout.dtype
        )
        traits = u.argsort(-1).transpose(-2, -1).flatten(1, 2)[:, : layout.slots].to(
            layout.dtype
        ) / (size - 1)
        family = torch.arange(layout.slots, device=layout.device).expand(layout.shape)
        return self.materialize(traits, family)

    def inherit(self, parents, rng):
        old = parents["traits"]
        u = rng.fork("mutation").uniform(*old.shape, dtype=old.dtype)
        delta = (u < self.mutation / 2).long() - (u >= 1 - self.mutation / 2).long()
        traits = (old + delta / (self.levels - 1)).clamp(0, 1)
        return self.materialize(traits, parents["lineage"])


def controller(root, seed):
    brain = a.read(root, "adaptive", seed)
    brain.memory = Retention(brain.memory)
    return brain.requires_grad_(False).eval()


def setup(
    root, seed, case, expression, *, design=DESIGN, base=BASE, device="cpu", debug=False
):
    if case not in CHANGES or expression not in EXPRESSIONS:
        raise ValueError("Unknown change or retention expression")
    config = replace(base, transition=case)
    if any(
        getattr(config, k) != getattr(a.TASK, k)
        for k in ("rays", "channels", "measure_speed", "speed_zero", "speed_scale")
    ):
        raise ValueError("Use calibrated receptors for the trained actor")
    genome = Persistence(
        levels=design.founders, mutation=design.mutation, express=expression == "active"
    )
    return build(
        config,
        controller(root, seed),
        genome,
        capacity=design.capacity,
        founders=design.founders,
        debug=debug,
    ).to(device)


def family_counts(pop, count):
    identities = torch.arange(count, device=pop.uid.device)
    return ((pop.genes["lineage"][..., None] == identities) & pop.alive[..., None]).sum(
        1
    )


@torch.inference_mode()
def follow(sim, design, seed):
    state = sim.start(design.worlds, seed=seed)
    start = state.groups["residents"]
    initial = start.genes["traits"][:, : design.founders]
    last = mean_living(start.genes["traits"], start).double()
    attribution = torch.zeros(
        (*last.shape, len(DECOMPOSITION)), device=last.device, dtype=torch.float64
    )
    counts = torch.zeros(
        (design.worlds, len(SCALARS)), device=last.device, dtype=torch.long
    )
    lost = torch.zeros(design.worlds, device=last.device, dtype=torch.float64)
    invalid = torch.zeros(design.worlds, device=last.device, dtype=torch.bool)
    history = []
    for tick in range(1, design.schedule[-1] + 1):
        old = state.groups["residents"]
        result = sim(state)
        r = result.records["residents"]
        e = r.events
        state = result.state
        pop = state.groups["residents"]
        counts.add_(
            torch.stack(
                (
                    r.newborn.sum(1),
                    r.died.sum(1),
                    e["expired"].sum(1),
                    e["starved"].sum(1),
                    e["injured"].sum(1),
                    e["touch"][..., 0].long().sum(1),
                    e["touch"][..., 1].long().sum(1),
                    old.size,
                    e["missed"].long().sum(1),
                    pop.size == design.capacity,
                    pop.size > 0,
                ),
                1,
            )
        )
        lost.add_(e["lost"].double().sum(1))
        components = change(old, pop, r, "traits")
        attribution.add_(torch.stack([components[k] for k in DECOMPOSITION], -1))
        # An empty population has no mean. Hold the last defined state.
        last = select(
            pop.size > 0, mean_living(pop.genes["traits"], pop).double(), last
        )
        invalid |= (old.size == 0) & (pop.size != 0)
        invalid |= r.reproduced.sum(1) != r.newborn.sum(1)
        invalid |= (pop.memory["valid"].any(-1) & r.newborn).any(-1)
        invalid |= ((pop.memory["scores"] != 0).any(-1) & r.newborn).any(-1)
        if tick in design.schedule:
            history.append(
                {
                    "counts": counts.clone(),
                    "mean": last.clone(),
                    "causes": attribution.clone(),
                    "size": pop.size,
                    "families": family_counts(pop, design.founders),
                    "generation": mean_living(pop.generation.float(), pop),
                    "balance": pop.body["balance"].double().sum(1),
                    "lost": lost.clone(),
                }
            )
    if invalid.any():
        raise ValueError("Unbalanced births, revival or newborn recollection")
    return {
        "initial": initial.cpu().tolist(),
        "motion_first": state.fields["speed_first"].squeeze(-1).cpu().tolist(),
        "checkpoints": {
            k: torch.stack([h[k] for h in history]).cpu().tolist() for k in history[0]
        },
    }


def inspect(raw, design, base=BASE):
    """Rebuild totals and check accounting identities with all starting worlds."""
    shape = (len(design.schedule), design.worlds)
    expected = {
        "counts": (*shape, len(SCALARS)),
        "size": shape,
        "mean": (*shape, len(TRAITS)),
        "causes": (*shape, len(TRAITS), len(DECOMPOSITION)),
        "families": (*shape, design.founders),
        "generation": shape,
        "lost": shape,
        "balance": shape,
    }
    h = {k: torch.tensor(v, dtype=torch.float64) for k, v in raw["checkpoints"].items()}
    start = torch.tensor(raw["initial"], dtype=torch.float64)
    order = torch.arange(design.founders, dtype=torch.float64) / (design.founders - 1)
    law = torch.tensor(raw["motion_first"])
    if (
        set(h) != set(expected)
        or any(not x.isfinite().all() or x.shape != expected[k] for k, x in h.items())
        or start.shape != (design.worlds, design.founders, len(TRAITS))
        or not torch.allclose(
            start.sort(1).values,
            order[None, :, None].expand_as(start),
            rtol=0,
            atol=1e-6,
        )
        or law.dtype != torch.bool
        or law.shape != (design.worlds,)
    ):
        raise ValueError("Invalid founders or census dimensions")
    counts = {k: h["counts"][..., i] for i, k in enumerate(SCALARS)}
    size = h["size"]
    families = h["families"]
    clock = torch.tensor(design.schedule, dtype=torch.float64)[:, None]
    if (
        any((v < 0).any() for k, v in h.items() if k != "causes")
        or any(
            not torch.equal(h[k], h[k].round()) for k in ("counts", "families", "size")
        )
        or size.max() > design.capacity
        or not torch.equal(design.founders + counts["births"] - counts["deaths"], size)
        or not torch.equal(families.sum(2), size)
        or (families.gt(0).double().diff(dim=0) > 0).any()
        or (h["counts"].diff(dim=0) < 0).any()
        or (h["lost"].diff(dim=0) < 0).any()
        or (counts["duration"] > clock).any()
        or (counts["full"] > counts["duration"]).any()
        or (counts["alive_ticks"] > design.capacity * clock).any()
        or ((size > 0) != (counts["duration"] == clock)).any()
        or (
            counts["duration"][1:][size[:-1] == 0]
            != counts["duration"][:-1][size[:-1] == 0]
        ).any()
        or any(
            (counts[k] > counts["deaths"]).any()
            for k in ("expired", "starved", "injured")
        )
        or (
            (counts["expired"] + counts["starved"] + counts["injured"])
            < counts["deaths"]
        ).any()
        or h["mean"].max() > 1
        or (h["balance"] > size * base.life.capacity + 1e-5).any()
        or not torch.equal(
            h["mean"][1:][size[:-1] == 0], h["mean"][:-1][size[:-1] == 0]
        )
    ):
        raise ValueError("Inconsistent population or family history")
    drift = (h["mean"] - start.mean(1) - h["causes"].sum(-1)).abs()
    budget = (
        design.founders * base.life.founder_energy
        + counts["gain"]
        - h["lost"]
        - h["balance"]
    ).abs()
    if drift.max() > 2e-5 or budget.max() > 0.002:
        raise ValueError(
            f"Unaccounted trait or energy change {drift.max()} {budget.max()}"
        )
    table = {
        **counts,
        "size": size,
        "active": size.gt(0).double(),
        "generation": h["generation"],
        "families": families.gt(0).sum(-1).double(),
        "balance": h["balance"],
        "lost": h["lost"],
        "lineage_max": families.max(-1).values / size.clamp_min(1),
    }
    for i, key in enumerate(TRAITS):
        table[key] = h["mean"][..., i]
        for j, component in enumerate(DECOMPOSITION):
            table[f"{key}_{component}"] = h["causes"][..., i, j]
    return {
        "means": {k: v.mean(1).tolist() for k, v in table.items()},
        "max_energy_error": budget.max().item(),
        "max_trait_error": drift.max().item(),
        "motion_first": law.sum().item(),
    }


def summarize(rows):
    means = {
        k: {
            m: torch.tensor([row[k]["means"][m] for row in rows], dtype=torch.float64)
            .mean(0)
            .tolist()
            for m in item["means"]
        }
        for k, item in rows[0].items()
    }
    differences = {}
    for case in CHANGES[1:]:
        for metric in (
            *TRAITS,
            *(f"{k}_{c}" for k in TRAITS for c in DECOMPOSITION),
            "active",
            "births",
            "deaths",
            "gain",
            "harm",
            "size",
            "families",
            "duration",
        ):
            values = {}
            for mode in EXPRESSIONS:

                def group(condition, mode=mode, metric=metric):
                    return torch.tensor(
                        [r[f"{mode}.{condition}"]["means"][metric] for r in rows],
                        dtype=torch.float64,
                    )

                values[mode] = group("stable") - group(case)
                differences[f"{case}.{metric}.{mode}"] = values[mode]
            differences[f"{case}.{metric}.adjusted"] = (
                values["active"] - values["silent"]
            )
    return {
        "means": means,
        "contrasts": paired_curves(differences, seed=BOOT, repeats=32768),
    }


def study(
    root,
    out,
    device="cpu",
    *,
    seeds=SEEDS,
    design=DESIGN,
    base=BASE,
    resume=False,
    audit=False,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify distinct controllers")
    records = []
    for seed in seeds:
        world_seed = design.seed + SEEDS.index(seed)
        source = root / f"adaptive-{seed}.json.gz"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        results = {}
        reference = None
        for mode in EXPRESSIONS:
            for case in CHANGES:
                clock = monotonic()
                name = f"{mode}.{case}"
                path = out / str(seed) / f"{name}.json.gz"
                settings = {
                    "actor": seed,
                    "digest": digest,
                    "world_seed": world_seed,
                    "design": {**asdict(design), "schedule": list(design.schedule)},
                    "case": asdict(replace(base, transition=case)),
                    "expression": mode,
                    "traits": list(TRAITS),
                    "counts": list(SCALARS),
                    "causes": list(DECOMPOSITION),
                }
                existing = audit or (resume and path.exists())
                if existing:
                    data = load(path)
                    if data["settings"] != settings:
                        raise ValueError("Different actors or population design")
                    raw = data["data"]
                else:
                    engine = setup(
                        root, seed, case, mode, design=design, base=base, device=device
                    )
                    raw = follow(engine, design, world_seed)
                match = (raw["initial"], raw["motion_first"])
                if reference is None:
                    reference = match
                elif match != reference:
                    raise ValueError("Mismatched initial conditions")
                entry = inspect(raw, design, base)
                if not existing:
                    save(
                        path,
                        {
                            "data": raw,
                            "settings": settings,
                            "device": device,
                            "torch": str(torch.__version__),
                        },
                    )
                results[name] = entry
                m = entry["means"]
                print(
                    seed,
                    name,
                    *(f"{k} {m[k][-1]:.4f}" for k in (*TRAITS, "active", "families")),
                    "seconds",
                    round(monotonic() - clock, 1),
                    flush=True,
                )
        records.append(results)
    if tuple(seeds) == SEEDS and design == DESIGN and base == BASE:
        report = {
            "seeds": list(seeds),
            "ticks": list(design.schedule),
            "fits": records,
            "pilot": records[0],
            "main": summarize(records[1:]),
        }
        path = out / "summary.json"
        if audit:
            if load(path) != report:
                raise ValueError("Summary differs from population histories")
        else:
            save(path, report)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/seasons"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
