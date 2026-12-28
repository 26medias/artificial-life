"""Compete for material in changing light with a privately learned sensory link."""

from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Engine, Organism
from alife.experiments import competition as c
from alife.experiments import twilight as t
from alife.experiments.archive import load, save
from alife.habitats.daylight import Cycle, Daylight, EmittingCommunity, WiredMotor
from alife.habitats.vapor import CHEMISTRY
from alife.neural.pairing import Pairing
from alife.neural.variants import InheritedPair

SEEDS = t.SEEDS
BOOT = 173151
LIGHT = Cycle()
GROUP = "residents"
DEFAULT = replace(c.DEFAULT, seed=173031, schedule=(48, 96, 192, 384, 768))
LIFE = ("resident_ticks", "births", "deaths", "gain", "harm", "effort")
PROBES = ("alive", "acquired", "changed", "tv", "recall")
PRIVATE = (
    "association",
    "occupied",
    "working",
    "pool",
    "recent_light",
    "recent_odor",
    "prior_key",
)


@dataclass(frozen=True)
class Trial:
    first: str
    second: str | None = None
    swap: bool = False
    releases: int = 7
    emission: float = 0.05

    def __post_init__(self):
        if (
            self.first not in ("learn", "absent")
            or self.second not in (None, "absent", "scrambled")
            or (self.second is not None and self.first != "learn")
            or (self.swap and self.second is None)
        ):
            raise ValueError("Unknown sensory competition")


def comparisons():
    base = {
        "mixed": Trial("learn", "absent"),
        "scrambled": Trial("learn", "scrambled"),
        "brief": Trial("learn", "absent", releases=1),
        "learn": Trial("learn"),
        "absent": Trial("absent"),
    }
    return {
        **base,
        **{"swap_" + k: replace(v, swap=True) for k, v in base.items() if v.second},
    }


class Scrambled(Pairing):
    """Cyclically reassign only the six predicted visual channels at retrieval."""

    def forward(self, weights, source):
        return super().forward(weights, source).roll(1, -1)


def actors(source):
    model = t.controller(source, t.conditions()["ordinary"])
    absent = deepcopy(model)
    absent.link.rate = 0.0
    wrong = deepcopy(model)
    link = model.link
    wrong.link = Scrambled(link.source, link.target, rate=link.rate)
    return {"learn": model, "absent": absent, "scrambled": wrong}


def build(
    models,
    trial,
    population=c.DEFAULT.population,
    *,
    cfg=c.BASE,
    cycle=LIGHT,
    debug=False,
):
    chem = replace(CHEMISTRY, releases=trial.releases)
    brain = InheritedPair(models[trial.first], models.get(trial.second))
    if trial.second and brain.second is None:
        raise ValueError("Missing competing controller")
    for motor in (brain.first, brain.second):
        if motor is not None and (
            motor.spec.rays != cfg.rays
            or motor.spec.sites != chem.sites
            or motor.link.source != chem.compounds
            or motor.link.target != cfg.channels
        ):
            raise ValueError("A controller needs matching sensory arrays")
    organism = Organism(
        population.capacity,
        Daylight(cfg, chem, cycle),
        brain,
        WiredMotor(cfg, chem.compounds),
        c.Clones(population.founders, complement=trial.swap),
    )
    return Engine(
        EmittingCommunity(
            cfg, {GROUP: population.founders}, chem, emission=trial.emission
        ),
        {GROUP: organism},
        debug=debug,
    )


def activity(old, record):
    values = torch.stack(
        (
            old.alive,
            record.reproduced,
            record.died,
            *record.events["touch"].unbind(-1),
            record.events["effort"],
        ),
        -1,
    )
    return (c.groups(old)[..., None] * values[..., None, :]).long().sum(1)


class Observe:
    """Measure the contribution of each living body's acquired map at dusk."""

    def __init__(self, model, cycle):
        self.model = model
        self.cycle = cycle
        self.phase = [0, 0]
        self.probes = []
        self.invalid = None

    def __call__(self, tick, old, record, new):
        day = self.cycle.lit(tick)
        self.phase[int(not day)] += activity(old, record)
        if tick == 0 or day or not self.cycle.lit(tick - 1):
            return
        # Only the first lineage uses this model. The replay receives local
        # observations, private memory and no lineage or experiment labels.
        live = old.alive & old.genes["variant"]
        w = old.memory["association"]
        acquired = w.ne(0).any((-1, -2))
        memory = {**old.memory, "association": torch.zeros_like(w)}
        branch = self.model.step(record.observations, memory, {})
        left = record.signals["logits"]
        right = branch.signals["logits"]
        tv = 0.5 * (left.softmax(-1) - right.softmax(-1)).abs().sum(-1)
        recall = (
            record.signals["recall"][..., 0] - branch.signals["recall"][..., 0]
        ).abs()
        error = (live & ~acquired & ((tv != 0) | (recall != 0))).any()
        self.invalid = error if self.invalid is None else self.invalid | error
        values = torch.stack(
            (live, acquired, left.argmax(-1) != right.argmax(-1), tv, recall), -1
        )
        self.probes.append((live[..., None] * values).sum(1, dtype=torch.float64))

    def results(self):
        if not self.probes or self.invalid:
            raise ValueError(
                "Expected dusk observations with exact agreement at zero weights"
            )
        return {
            "phases": torch.stack(self.phase).tolist(),
            "dusk": torch.stack(self.probes).tolist(),
        }


@torch.inference_mode()
def measure(engine, seed, design=DEFAULT):
    spec = engine.groups[GROUP]
    observer = Observe(spec.controller.first, spec.sensor.cycle)
    result = c.measure(engine, seed, design, empty_at_birth=PRIVATE, observe=observer)
    return {"lineages": result, **observer.results()}


def inspect_activity(result, design):
    stats = c.inspect(result["lineages"], design)
    counts = torch.tensor(result["lineages"]["counts"][-1], dtype=torch.float64)
    phase = torch.tensor(result["phases"], dtype=torch.float64)
    if (
        phase.shape != (2, design.worlds, 2, len(LIFE))
        or not torch.isfinite(phase).all()
        or phase.min() < 0
        or not torch.equal(phase, phase.round())
        or not torch.equal(phase.sum(0), counts[..., [c.COUNTS.index(k) for k in LIFE]])
        or (phase[..., 1:3] > phase[..., :1]).any()
        or (phase[..., -1] > phase[..., 0]).any()
    ):
        raise ValueError("Day and night activity must account for every life")
    metrics = stats["means"]
    for i, light in enumerate(("day", "night")):
        for j, variant in enumerate(("first", "second")):
            p = phase[i, :, j].sum(0)
            if p[0] <= 0:
                raise ValueError("Cannot measure an inactive phase")
            for k, name in enumerate(LIFE):
                metrics[f"{light}.{variant}.{name}"] = [float(p[k] / design.worlds)]
                if name != "resident_ticks":
                    metrics[f"{light}.{variant}.{name}_rate"] = [
                        float(1000 * p[k] / p[0])
                    ]
    return stats


def inspect(result, trial, design=DEFAULT):
    stats = inspect_activity(result, design)
    times = range(LIGHT.day, design.schedule[-1], LIGHT.period)
    probe = torch.tensor(result["dusk"], dtype=torch.float64)
    if (
        probe.shape != (len(times), design.worlds, len(PROBES))
        or not torch.isfinite(probe).all()
        or probe.min() < 0
        or not torch.equal(probe[..., :3], probe[..., :3].round())
        or (probe[..., 0] > design.population.capacity).any()
        or (probe[..., 1] > probe[..., 0]).any()
        or (probe[..., 2] > probe[..., 1]).any()
        or (probe[..., 3] > probe[..., 1] + 1e-6).any()
        or (probe[..., 4] > 2 * probe[..., 1] + 1e-6).any()
        or (probe[..., 3:][probe[..., 1] == 0] != 0).any()
        or (trial.first == "absent" and probe[..., 1:].any())
    ):
        raise ValueError("Invalid count, recall or action change at dusk")
    for i, tick in enumerate(times):
        if tick in design.schedule:
            size = result["lineages"]["size"][design.schedule.index(tick)]
            if not torch.equal(probe[i, :, 0], torch.tensor(size)[:, 0].double()):
                raise ValueError("A dusk census omitted a living body")
    metrics = stats["means"]
    total = probe.sum((0, 1))
    if total[0] <= 0:
        raise ValueError("No eligible decisions")
    for j, name in enumerate(PROBES):
        metrics["dusk." + name] = [float(total[j] if not j else total[j] / total[0])]
    return stats


def combine(rows, design=DEFAULT):
    return matched(rows, design, comparisons(), inspect)


def matched(rows, design, trials, inspector):
    if set(rows) != set(trials) or design.schedule[0] != LIGHT.day:
        raise ValueError("Compare all conditions including the first daylight census")
    reference = next(k for k, trial in trials.items() if not trial.swap)
    first = rows[reference]["lineages"]
    labels = torch.tensor(first["founders"])
    day = torch.tensor(first["counts"][0])
    info = {}
    for arm, trial in trials.items():
        raw = rows[arm]["lineages"]
        if not torch.equal(
            torch.tensor(raw["founders"]), ~labels if trial.swap else labels
        ) or not torch.equal(
            torch.tensor(raw["counts"][0]), day.flip(1) if trial.swap else day
        ):
            raise ValueError("Unmatched founders or a change before the first night")
        info[arm] = inspector(rows[arm], trial, design)
    values = {}
    for arm, trial in trials.items():
        if trial.swap:
            continue
        x = info[arm]["means"]
        if trial.second is not None:
            y = info["swap_" + arm]["means"]
            values[arm] = {
                k: [(a + b) * 0.5 for a, b in zip(x[k], y[k], strict=True)] for k in x
            }
        else:
            values[arm] = x
    return {
        "metrics": values,
        "energy_error": max(v["energy_error"] for v in info.values()),
    }


def summarize(fits, *, repeats=32768):
    if set(fits) != set(SEEDS):
        raise ValueError("Use every starting motor")
    data = {}
    for arm, values in fits[SEEDS[0]]["metrics"].items():
        for k in values:
            data[arm + "." + k] = torch.tensor(
                [fits[s]["metrics"][arm][k] for s in SEEDS[1:]], dtype=torch.float64
            )
    means = {k: v.mean(0).tolist() for k, v in data.items()}
    contrasts = {}
    for arm in ("mixed", "scrambled", "brief"):
        for k in ("advantage", "dusk.tv", "dusk.changed", "dusk.recall"):
            name = arm + "." + k
            contrasts[name] = data[name]
        for k in (*LIFE, "only", "size"):
            contrasts[arm + "." + k] = (
                data[f"{arm}.first.{k}"] - data[f"{arm}.second.{k}"]
            )
        for light in ("day", "night"):
            for k in LIFE[1:]:
                contrasts[f"{arm}.{light}.{k}_rate"] = (
                    data[f"{arm}.{light}.first.{k}_rate"]
                    - data[f"{arm}.{light}.second.{k}_rate"]
                )
    for k in (*LIFE, "size", "extinct"):
        contrasts["population." + k] = data["learn." + k] - data["absent." + k]
    contrasts["duration"] = data["brief.advantage"] - data["mixed.advantage"]
    contrasts["scramble_cost"] = data["scrambled.advantage"] - data["mixed.advantage"]
    return {
        "seeds": list(SEEDS),
        "ticks": list(DEFAULT.schedule),
        "fits": {str(k): v for k, v in fits.items()},
        "means": means,
        "intervals": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def settings(seed, root, trial, design):
    chem = asdict(replace(CHEMISTRY, releases=trial.releases))
    del chem["window"]
    return {
        "seed": seed,
        "world_seed": design.seed + SEEDS.index(seed),
        "policy": hashlib.sha256(
            (root / f"motor-{seed}.json.gz").read_bytes()
        ).hexdigest(),
        "worlds": design.worlds,
        "ticks": list(design.schedule),
        "population": asdict(design.population),
        "habitat": asdict(c.BASE),
        "trial": asdict(trial),
        "illumination": asdict(LIGHT),
        "chemistry": chem,
        "rate": t.Trial.rate,
        "frames": t.Trial.frames,
        "phases": list(LIFE),
        "counts": list(c.COUNTS),
        "probes": list(PROBES),
    }


def study(
    out,
    device="cpu",
    *,
    root=t.ROOT,
    seeds=SEEDS,
    design=DEFAULT,
    resume=False,
    audit=False,
    reproduce=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(SEEDS)
        or design.schedule[0] != LIGHT.day
    ):
        raise ValueError("Use distinct fitted motors with a census at first dusk")
    fits = {}
    for seed in seeds:
        models = actors(t.n.read(root, seed, device="cpu" if audit else device))
        rows = {}
        for arm, trial in comparisons().items():
            start = monotonic()
            meta = settings(seed, root, trial, design)
            path = out / f"{arm}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                data = load(path)
                if data["settings"] != meta:
                    raise ValueError("Changed motor or habitat")
            if not reuse or reproduce:
                engine = build(models, trial, design.population).to(device)
                result = measure(engine, meta["world_seed"], design)
                if reproduce and result != data["results"]:
                    raise ValueError("Population replay differs")
                data = {
                    "settings": meta,
                    "torch": str(torch.__version__),
                    "device": str(device),
                    "results": result,
                }
            rows[arm] = data["results"]
            stats = inspect(rows[arm], trial, design)["means"]
            if not reuse:
                save(path, data)
            print(
                seed,
                arm,
                *(
                    f"{k}={stats[k][-1]:.5f}"
                    for k in ("advantage", "resident_ticks", "extinct", "dusk.tv")
                ),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        fits[seed] = combine(rows, design)
        print(
            "paired",
            seed,
            *(
                f"{a}={fits[seed]['metrics'][a]['advantage'][-1]:.5f}"
                for a in ("mixed", "scrambled", "brief")
            ),
            flush=True,
        )
    if tuple(seeds) == SEEDS and design == DEFAULT:
        path = out / "summary.json"
        report = summarize(fits)
        if audit or reproduce:
            if load(path) != report:
                raise ValueError("Saved summary differs")
        else:
            save(path, report)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=t.ROOT)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--out", type=Path, default=Path("runs/daylight"))
    p.add_argument("--device", default="cpu")
    mode = p.add_mutually_exclusive_group()
    for option in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
