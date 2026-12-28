"""Audit changing populations and test inherited differences in fresh lives."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.analysis.estimates import paired_estimate
from alife.core import FounderGenome, RandomStream, gather
from alife.experiments import recognition as exp
from alife.experiments.archive import load, save

REPEATS = 8
HORIZON = 96
BOOT_SEED = 113191
SOURCES = ("founders", "stable", "rapid")
TESTS = {"stable": 0.0, "rapid": 1.0}


def sample(data, cfg):
    """Draw occupied slots uniformly, with replacement. Use the same quantiles."""
    draw = RandomStream(cfg.seed, "cpu", "cohort").uniform(cfg.worlds, REPEATS)
    if data is None:
        order = (draw * cfg.slots).long()
        # Each quantile occurs once in each founder population. The neutral
        # locus is also sampled, although it has no effect in the assay.
        order2 = (
            RandomStream(cfg.seed, "cpu", "marker")
            .uniform(cfg.worlds, cfg.slots)
            .argsort(1)
        )
        return {
            name: ((k.float() + 0.5) * exp.LIMIT / cfg.slots).reshape(-1, 1)
            for name, k in zip(exp.LOCI, (order, gather(order2, order)), strict=True)
        }
    _, live, genes = exp.recover(data, cfg)
    rank = (draw * live.sum(-1, keepdim=True)).long()
    index = (rank[..., None] >= live.long().cumsum(-1)[:, None, :]).sum(-1)
    if not gather(live, index).all():
        raise RuntimeError("Selected an empty body")
    values = gather(genes, index).float().reshape(-1, 1, len(exp.LOCI))
    return {name: values[..., i] for i, name in enumerate(exp.LOCI)}


def conditions(base):
    return replace(
        base,
        worlds=base.worlds * REPEATS,
        slots=1,
        ticks=HORIZON,
        lifespan=HORIZON + 1,
        seed=base.seed + 100_000,
        maintenance=0.025,
        movement=0.015,
    )


@torch.inference_mode()
def new_life(brain, genes, base, rate):
    cfg = conditions(base)
    genome = FounderGenome(exp.OffsetGenome(0.0), genes)
    sim = exp.build(brain, "walker", rate, cfg, genome=genome, reproduce=False)
    state = sim.start(cfg.worlds, seed=cfg.seed)
    torch.testing.assert_close(state.groups[exp.GROUP].genes, genes)
    steps = torch.zeros(cfg.worlds, dtype=torch.long)
    openings = torch.zeros_like(steps)
    benefit = torch.zeros(cfg.worlds, dtype=torch.float64)
    harm = torch.zeros_like(benefit)
    for _ in range(cfg.ticks):
        step = sim(state)
        record = step.records[exp.GROUP]
        steps += record.uid[:, 0] >= 0
        openings += record.actions["intake"][:, 0] != 0
        benefit += record.events["gain"][:, 0]
        harm += record.events["harm"][:, 0]
        state = step.state
    return {
        "time": steps.tolist(),
        "openings": openings.tolist(),
        "gain": benefit.tolist(),
        "harm": harm.tolist(),
        "alive": state.groups[exp.GROUP].alive[:, 0].tolist(),
    }


def assay(data, base):
    cfg = conditions(base)
    if set(data) != {"time", "openings", "gain", "harm", "alive"}:
        raise ValueError("Incomplete common-environment record")
    x = {k: torch.tensor(v, dtype=torch.float64) for k, v in data.items()}
    t, o = x["time"], x["openings"]
    if (
        any(
            v.shape != (cfg.worlds,) or v.min() < 0 or not v.isfinite().all()
            for v in x.values()
        )
        or any((x[k] != x[k].round()).any() for k in ("time", "openings", "alive"))
        or t.min() < 1
        or t.max() > cfg.ticks
        or (o > t).any()
        or (x["alive"] * cfg.ticks > t).any()
        or (x["gain"] + x["harm"] > o + 1e-5).any()
    ):
        raise ValueError("Inconsistent newborn measurements")
    return {
        "time": float(t.mean()),
        "survival": float(x["alive"].mean()),
        "intake": float(o.sum() / t.sum()),
        "net": float((x["gain"] - x["harm"]).sum() / t.sum()),
    }


def inspect(root, base, seed):
    populations = {}
    banks = {"founders": None}
    for setting in exp.settings():
        data = load(root / str(seed) / f"{setting.name}.json.gz")
        if data["policy"] != seed:
            raise ValueError("Wrong population origin")
        populations[setting.name] = exp.validate(data, setting, base)
        if setting.name in ("walker-low-0", "walker-low-1"):
            banks["stable" if setting.replacement == 0.0 else "rapid"] = data
    survived = [
        torch.tensor(banks[k]["last"]["tick"]).eq(base.ticks)
        for k in ("stable", "rapid")
    ]
    return (
        populations,
        {k: sample(banks[k], base) for k in SOURCES},
        survived[0] & survived[1],
    )


def paired_survivors(cases, alive):
    """Exploratory sensitivity analysis for extinction in the two source worlds.

    Each world supplies REPEATS independent tests. Preserve the original world
    pairing and drop both partners if either last cohort predates the endpoint.
    """
    result = {"worlds": int(alive.sum())}
    mask = alive.repeat_interleave(REPEATS)
    for target in TESTS:
        duration = {
            source: torch.tensor(
                cases[source]["outcomes"][target]["time"], dtype=torch.float64
            )
            for source in ("rapid", "stable")
        }
        delta = duration["rapid"] - duration["stable"]
        result[target] = float(delta[mask].mean()) if mask.any() else None
    return result


def verify(raw, base, seed, populations, genes):
    if (
        raw["seed"] != seed
        or raw["ecology"] != asdict(base)
        or raw["test"] != asdict(conditions(base))
        or set(raw["cases"]) != set(SOURCES)
    ):
        raise ValueError("Incompatible common-environment record")
    garden = {}
    for name in SOURCES:
        data = raw["cases"][name]
        if data["genes"] != {k: v.tolist() for k, v in genes[name].items()} or set(
            data["outcomes"]
        ) != set(TESTS):
            raise ValueError("Unpaired ancestors or missing test habitat")
        garden[name] = {t: assay(data["outcomes"][t], base) for t in TESTS}
    return {"seed": seed, "populations": populations, "garden": garden}


def contrast(row):
    p, g = row["populations"], row["garden"]

    def change(field, suffix=""):
        return p["walker-low-1" + suffix][field] - p["walker-low-0" + suffix][field]

    direct = change("offset")
    drift = change("offset", "-silent")
    marker = change("marker")

    def advantage(test):
        return g["rapid"][test]["time"] - g["stable"][test]["time"]

    return {
        "offset": direct,
        "marker": marker,
        "unexpressed": drift,
        "minus_marker": direct - marker,
        "minus_unexpressed": direct - drift,
        "stable_time": advantage("stable"),
        "rapid_time": advantage("rapid"),
        "interaction": advantage("rapid") - advantage("stable"),
    }


def combine(values):
    if all(v is None for v in values):
        return None
    if isinstance(values[0], dict):
        return {k: combine([v[k] for v in values]) for k in values[0]}
    if isinstance(values[0], list):
        return [combine(column) for column in zip(*values, strict=True)]
    valid = [v for v in values if v is not None]
    return sum(valid) / len(valid)


def summarize(records):
    effects = [contrast(r) for r in records]
    return {
        "seeds": [r["seed"] for r in records],
        "means": {
            k: combine([r[k] for r in records])
            for k in ("populations", "garden", "paired_survivors")
        },
        "effects": {
            k: paired_estimate([v[k] for v in effects], seed=BOOT_SEED)
            for k in effects[0]
        },
        "records": records,
    }


def study(policies, root, out, seeds=None, *, resume=False, audit=False):
    if audit:
        meta = load(out / "summary.json")
        seeds = meta["seeds"]
    elif seeds is None:
        seeds = tuple(exp.SEEDS)
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or any(s not in exp.SEEDS for s in seeds)
    ):
        raise ValueError("Missing, unknown or duplicated policy")
    records = []
    for seed in seeds:
        base = exp.Ecology(seed=exp.SEEDS[seed])
        populations, genes, both_living = inspect(root, base, seed)
        path = out / f"{seed}.json.gz"
        if audit or (resume and path.exists()):
            raw = load(path)
        else:
            brain = exp.controller(policies, seed)
            raw = {
                "seed": seed,
                "ecology": asdict(base),
                "test": asdict(conditions(base)),
                "torch": str(torch.__version__),
                "cases": {
                    k: {
                        "genes": {n: v.tolist() for n, v in bank.items()},
                        "outcomes": {
                            name: new_life(brain, bank, base, rate)
                            for name, rate in TESTS.items()
                        },
                    }
                    for k, bank in genes.items()
                },
            }
            save(path, raw)
        report = verify(raw, base, seed, populations, genes)
        report["paired_survivors"] = paired_survivors(raw["cases"], both_living)
        records.append(report)
        print(
            seed,
            {k: round(value, 4) for k, value in contrast(report).items()},
            flush=True,
        )
    summary = summarize(records)
    if audit:
        if summary != meta:
            raise ValueError("Published summary differs from the individual records")
    else:
        save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policies", type=Path, default=Path("results/appraisal/policies"))
    p.add_argument("--root", type=Path, default=Path("results/recognition"))
    p.add_argument("--out", type=Path, default=Path("runs/recognition-gardens"))
    p.add_argument("--seeds", nargs="+", type=int, choices=exp.SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    report = study(
        args.policies,
        args.root,
        args.out,
        args.seeds,
        resume=args.resume,
        audit=args.audit,
    )
    print(
        "Checked", len(report["records"]), "complete population and transplant blocks."
    )
