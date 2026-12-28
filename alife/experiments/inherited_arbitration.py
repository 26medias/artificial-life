"""Follow lineages inheriting alternative ways to use an acquired sensory link."""

from __future__ import annotations

import argparse
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import arbitration as a
from alife.experiments import daylight as d
from alife.experiments import evaluate_arbitration as e
from alife.experiments.archive import load, save
from alife.neural.variants import InheritedPair

DEFAULT = replace(d.DEFAULT, seed=174801)
BOOT = 174851
OTHERS = ("plain", "full", "calibrated", "direct")
EMPTY = tuple(prefix + k for prefix in ("a.", "b.") for k in d.PRIVATE) + (
    "g.pool",
    "g.drive",
    "g.history",
)
CALIBRATION = Path("runs/evaluation-arbitration")


@dataclass(frozen=True)
class Trial:
    second: str
    weight: float | None
    swap: bool

    def __post_init__(self):
        if self.second not in OTHERS or (
            self.second == "direct"
            and self.weight is not None
            or self.second != "direct"
            and (self.weight is None or not 0 <= self.weight <= 1)
            or self.second in e.FIXED
            and self.weight != e.FIXED[self.second]
        ):
            raise ValueError("Expected a gate or a valid fixed control")


def comparisons(calibration):
    return {
        ("swap_" if swap else "") + k: Trial(
            k, calibration if k == "calibrated" else e.FIXED.get(k), swap
        )
        for k in OTHERS
        for swap in (False, True)
    }


def engine(models, trial, population):
    pool = models["pool"]
    if trial.second == "direct":
        other = models["direct"]
    else:
        # A new output setting, with the same frozen modules and private state layout.
        other = copy(pool)
        other.fixed = trial.weight
    genome = d.c.Clones(population.founders, complement=trial.swap)
    sim = a.crowded(InheritedPair(pool, other), population=population, genome=genome)
    return sim.to(next(pool.parameters()).device)


@torch.inference_mode()
def measure(models, trial, index, design=DEFAULT):
    sim = engine(models, trial, design.population)
    phases = [0, 0]
    changes = 0

    def observe(tick, old, record, new):
        nonlocal changes
        dark = not d.LIGHT.lit(tick)
        phases[int(dark)] += d.activity(old, record)
        if dark:
            w = record.signals["weight"].double()
            full, plain, tv = record.signals["features"][..., -3:].double().unbind(-1)
            values = torch.stack((w, w.square(), tv, w * tv, full, plain), -1)
            mask = d.c.groups(old)
            changes += (mask[..., None] * values.unsqueeze(-2)).sum((0, 1))

    lineages = d.c.measure(sim, index, design, empty_at_birth=EMPTY, observe=observe)
    return {
        "lineages": lineages,
        "phases": torch.stack(phases).tolist(),
        "changes": changes.tolist(),
    }


def inspect(row, trial, design):
    report = d.inspect_activity(row, design)
    counts = torch.tensor(row["phases"][1], dtype=torch.float64).sum(0)
    moments = torch.tensor(row["changes"], dtype=torch.float64)
    if moments.shape != (2, len(e.MOMENTS)):
        raise ValueError("Expected both lineages' nighttime decisions")
    for i, name in enumerate(("first", "second")):
        n = counts[i, 0]
        e.check_moments(moments[i], n, None if i == 0 else trial.weight)
        for k, value in zip(e.MOMENTS, (moments[i] / n).tolist(), strict=True):
            report["means"][f"night.{name}.{k}"] = [value]
    return report


def summarize(fits, *, repeats=32768):
    if set(fits) != set(a.SEEDS):
        raise ValueError("Expected each starting motor")
    data = {}
    contrasts = {}
    for k in OTHERS:
        for name in fits[a.SEEDS[0]]["metrics"][k]:
            data[k + "." + name] = torch.tensor(
                [fits[seed]["metrics"][k][name] for seed in a.SEEDS[1:]],
                dtype=torch.float64,
            )
        prefix = k + "."
        contrasts[prefix + "advantage"] = data[prefix + "advantage"]
        for metric in (*d.LIFE, "only", "size"):
            contrasts[prefix + metric] = (
                data[prefix + "first." + metric] - data[prefix + "second." + metric]
            )
        for metric in (*(s + "_rate" for s in d.LIFE[1:]), *e.MOMENTS):
            p = prefix + "night."
            contrasts[p + metric] = (
                data[p + "first." + metric] - data[p + "second." + metric]
            )
    return {
        "seeds": list(a.SEEDS),
        "ticks": list(DEFAULT.schedule),
        "fits": {str(s): v for s, v in fits.items()},
        "means": {k: v.mean(0).tolist() for k, v in data.items()},
        "intervals": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def calibration(folder, seed, hashes, design=e.DEFAULT):
    data = load(folder / f"calibrate-crowded-{seed}.json.gz")
    if data["settings"] != e.settings(seed, "crowded", None, hashes, design):
        raise ValueError("Changed controllers or calibration")
    return e.inspect(data["results"], "crowded", seed, design)["pool"]["all"]["weight"]


def study(
    out,
    gates=e.GATES,
    source=CALIBRATION,
    device="cpu",
    *,
    seeds=a.SEEDS,
    root=a.d.t.ROOT,
    design=DEFAULT,
    fit=a.DEFAULT,
    validation=e.DEFAULT,
    audit=False,
    reproduce=False,
    resume=False,
):
    if (
        not seeds
        or set(seeds) - set(a.SEEDS)
        or len(set(seeds)) != len(seeds)
        or sum((audit, reproduce, resume)) > 1
        or design.schedule[0] != d.LIGHT.day
        or design.schedule[-1] <= d.LIGHT.day
    ):
        raise ValueError(
            "Choose distinct motors, a single run mode and censuses including dusk and darkness"
        )
    fits = {}
    for seed in seeds:
        models, hashes = e.load_gates(
            gates, seed, root, fit, "cpu" if audit else device
        )
        w = calibration(source, seed, hashes, validation)
        trials = comparisons(w)
        index = design.seed + a.SEEDS.index(seed)
        rows = {}
        for name, trial in trials.items():
            start = monotonic()
            path = out / f"{name}-{seed}.json.gz"
            meta = {
                "seed": seed,
                "gates": hashes,
                "trial": asdict(trial),
                "index": index,
                "worlds": design.worlds,
                "population": asdict(design.population),
                "ticks": list(design.schedule),
                "cycle": asdict(d.LIGHT),
                "moments": list(e.MOMENTS),
                "phases": list(d.LIFE),
            }
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                data = load(path)
                if data["settings"] != meta:
                    raise ValueError("Changed competition settings")
            if not reuse or reproduce:
                row = measure(models, trial, index, design)
                if reproduce and row != data["results"]:
                    raise ValueError("Replayed population differs")
                data = {
                    "settings": meta,
                    "results": row,
                    "device": str(device),
                    "torch": str(torch.__version__),
                }
            rows[name] = data["results"]
            stats = inspect(rows[name], trial, design)
            if not reuse:
                save(path, data)
            print(
                seed,
                name,
                round(stats["means"]["advantage"][-1], 5),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        fits[seed] = d.matched(rows, design, trials, inspect)
        fits[seed]["calibrated"] = w
        print(
            "paired",
            seed,
            *(f"{k}={fits[seed]['metrics'][k]['advantage'][-1]:.5f}" for k in OTHERS),
            flush=True,
        )
    if (
        tuple(seeds) == a.SEEDS
        and design == DEFAULT
        and fit == a.DEFAULT
        and validation == e.DEFAULT
    ):
        summary = summarize(fits)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != summary:
                raise ValueError("Competition summary differs")
        else:
            save(path, summary)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=a.d.t.ROOT)
    p.add_argument("--gates", type=Path, default=e.GATES)
    p.add_argument("--source", type=Path, default=CALIBRATION)
    p.add_argument("--out", type=Path, default=Path("runs/inherited-arbitration"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=a.SEEDS)
    mode = p.add_mutually_exclusive_group()
    for name in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + name, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
