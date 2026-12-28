"""Change movement price at night and cross two private motor distributions."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.commands import CrossedMotor
from alife.analysis.estimates import paired_curves
from alife.experiments import daylight as d
from alife.experiments.archive import load, save

DEFAULT = replace(d.DEFAULT, seed=173301)
BOOT = 173351
ARMS = ("full", "free", "activity", "direction")
PRIVATE = tuple(a + k for a in ("a.", "b.") for k in d.PRIVATE)


@dataclass(frozen=True)
class Trial:
    component: str
    price: float
    swap: bool = False

    def __post_init__(self):
        if self.component not in (
            "full",
            "activity",
            "direction",
        ) or self.price not in (0.0, d.c.BASE.cost):
            raise ValueError("Expected one of the motor or price treatments")

    @property
    def pairing(self):
        return d.Trial("learn", "absent", self.swap)

    @property
    def second(self):
        return self.pairing.second


def comparisons():
    return {
        ("swap_" if swap else "") + arm: Trial(
            "full" if arm == "free" else arm,
            0.0 if arm == "free" else d.c.BASE.cost,
            swap,
        )
        for arm in ARMS
        for swap in (False, True)
    }


class Schedule:
    """Two physical configurations advance the same bodies and same private states."""

    def __init__(self, models, trial, population):
        def build(cost):
            cfg = replace(d.c.BASE, cost=cost)
            engine = d.build(models, trial.pairing, population, cfg=cfg)
            engine.groups[d.GROUP].controller = CrossedMotor(
                models["learn"], models["absent"], component=trial.component
            )
            return engine.to(models["learn"].motors.device)

        self.day = build(d.c.BASE.cost)
        self.night = self.day if trial.price == d.c.BASE.cost else build(trial.price)

    def start(self, *args, **kwargs):
        return self.day.start(*args, **kwargs)

    def __call__(self, state):
        return (self.day if d.LIGHT.lit(state.tick) else self.night)(state)


@torch.inference_mode()
def measure(models, trial, seed, design=DEFAULT):
    engine = Schedule(models, trial, design.population)
    phases = [0, 0]

    def observe(tick, old, record, new):
        phases[int(not d.LIGHT.lit(tick))] += d.activity(old, record)

    result = d.c.measure(engine, seed, design, empty_at_birth=PRIVATE, observe=observe)
    return {"lineages": result, "phases": torch.stack(phases).tolist()}


def inspect(result, trial, design):
    stats = d.inspect_activity(result, design)
    metrics = stats["means"]
    for name in ("first", "second"):
        prefix = f"night.{name}."
        metrics[prefix + "move_cost_rate"] = [
            trial.price * metrics[prefix + "effort_rate"][0]
        ]
    return stats


def combine(rows, design=DEFAULT):
    return d.matched(rows, design, comparisons(), inspect)


def summarize(fits, *, repeats=32768):
    if set(fits) != set(d.SEEDS):
        raise ValueError("Expected every starting motor")
    data = {}
    for arm in ARMS:
        for k in fits[d.SEEDS[0]]["metrics"][arm]:
            data[arm + "." + k] = torch.tensor(
                [fits[s]["metrics"][arm][k] for s in d.SEEDS[1:]], dtype=torch.float64
            )
    contrasts = {}
    for arm in ARMS:
        prefix = arm + "."
        contrasts[prefix + "advantage"] = data[prefix + "advantage"]
        if arm != "full":
            contrasts[arm + "-full"] = (
                data[prefix + "advantage"] - data["full.advantage"]
            )
        for k in (*d.LIFE, "only", "size"):
            contrasts[prefix + k] = (
                data[prefix + "first." + k] - data[prefix + "second." + k]
            )
        for k in (*d.LIFE[1:], "move_cost"):
            name = k + "_rate"
            contrasts[prefix + "night." + name] = (
                data[prefix + "night.first." + name]
                - data[prefix + "night.second." + name]
            )
    return {
        "starts": list(d.SEEDS),
        "ticks": list(DEFAULT.schedule),
        "fits": {str(s): v for s, v in fits.items()},
        "means": {k: v.mean(0).tolist() for k, v in data.items()},
        "intervals": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def study(
    out,
    device="cpu",
    *,
    root=d.t.ROOT,
    seeds=d.SEEDS,
    design=DEFAULT,
    audit=False,
    resume=False,
    reproduce=False,
):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(d.SEEDS):
        raise ValueError("Expected distinct fitted motors")
    fits = {}
    for seed in seeds:
        models = d.actors(d.t.n.read(root, seed, device="cpu" if audit else device))
        rows = {}
        for name, trial in comparisons().items():
            start = monotonic()
            meta = d.settings(seed, root, trial.pairing, design)
            meta.pop("probes")
            meta["intervention"] = asdict(trial)
            path = out / f"{name}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                data = load(path)
                if data["settings"] != meta:
                    raise ValueError("Changed trial or controller")
            if not reuse or reproduce:
                result = measure(models, trial, meta["world_seed"], design)
                if reproduce and data["results"] != result:
                    raise ValueError("Replayed competition differs")
                data = {
                    "settings": meta,
                    "torch": str(torch.__version__),
                    "device": str(device),
                    "results": result,
                }
            rows[name] = data["results"]
            result = inspect(rows[name], trial, design)
            if not reuse:
                save(path, data)
            print(
                seed,
                name,
                round(result["means"]["advantage"][-1], 5),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        fits[seed] = combine(rows, design)
        print(
            "paired",
            seed,
            *(f"{a}={fits[seed]['metrics'][a]['advantage'][-1]:.5f}" for a in ARMS),
            flush=True,
        )
    if tuple(seeds) == d.SEEDS and design == DEFAULT:
        path = out / "summary.json"
        report = summarize(fits)
        if audit or reproduce:
            if load(path) != report:
                raise ValueError("Summary differs")
        else:
            save(path, report)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=d.t.ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/night-cost"))
    parser.add_argument("--seeds", nargs="+", type=int, default=d.SEEDS)
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    for option in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
