"""Measure whether learning with visible peers helps under identical evaluation optics."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Engine, Organism
from alife.experiments import competition as c
from alife.experiments import escape
from alife.experiments import residents as r
from alife.experiments.archive import load, save
from alife.habitats.commons import Community, LivingMotor
from alife.habitats.retina import CommunityEye
from alife.neural.variants import InheritedPair

DEFAULT = replace(c.DEFAULT, seed=164101)
BOOT = 164151
OPPONENTS = ("dark", "transparent", "fresh", "transfer")
ALL = ("visible", *OPPONENTS)
MEASURES = (
    "resident_ticks",
    "size",
    "births",
    "effort",
    "gain",
    "harm",
    "missed",
    "deaths",
    "extinct",
    "duration",
    "net",
)


@dataclass(frozen=True)
class Treatment:
    first: str
    second: str | None = None
    optics: str = "visible"
    swap: bool = False

    def __post_init__(self):
        if (
            self.first not in ALL
            or self.optics not in r.OPTICS
            or (
                self.second is not None
                and (
                    self.first != "visible"
                    or self.second not in OPPONENTS
                    or self.optics != "visible"
                )
            )
            or (self.swap and self.second is None)
        ):
            raise ValueError("Invalid inherited policy or optical comparison")


def treatments(actors=ALL):
    """Mixed trials always have common optics. Sensor changes use single actors."""
    if not actors or len(set(actors)) != len(actors) or set(actors) - set(ALL):
        raise ValueError("Use distinct available actors")
    result = {k: Treatment(k) for k in actors}
    if "visible" in actors:
        for name in OPPONENTS:
            if name in actors:
                result["vs_" + name] = Treatment("visible", name)
                result["swap_" + name] = Treatment("visible", name, swap=True)
    for optic in ("dark", "transparent"):
        for actor in ("visible", optic):
            if actor in actors:
                result[f"{actor}_under_{optic}"] = Treatment(actor, optics=optic)
    return result


def assemble(brains, treatment, design=DEFAULT, *, debug=False):
    first = brains[treatment.first]
    second = None if treatment.second is None else brains[treatment.second]
    return community(
        first, second, design, bodies=treatment.optics, swap=treatment.swap, debug=debug
    )


def community(first, second, design, *, bodies, swap=False, debug=False):
    """One physical population with identical optics for both inherited actors."""
    brain = InheritedPair(first, second)
    pop = design.population
    group = Organism(
        pop.capacity,
        CommunityEye(c.BASE, bodies=bodies),
        brain,
        LivingMotor(c.BASE),
        c.Clones(pop.founders, complement=swap),
    )
    return Engine(
        Community(c.BASE, {r.GROUP: pop.founders}), {r.GROUP: group}, debug=debug
    )


def combine(rows, design=DEFAULT):
    cases = treatments()
    if rows.keys() != cases.keys():
        raise ValueError("Run every match and single-policy control")
    assignment = torch.tensor(rows["visible"]["founders"])
    results = {}
    for k, v in rows.items():
        info = c.inspect(v, design)["means"]
        if not torch.equal(
            torch.tensor(v["founders"]), ~assignment if cases[k].swap else assignment
        ):
            raise ValueError(
                "Expected matching initial locations with paired assignments"
            )
        info["net"] = [
            a - b - c.BASE.cost * d
            for a, b, d in zip(info["gain"], info["harm"], info["effort"], strict=True)
        ]
        results[k] = info
    for name in OPPONENTS:
        left, right = results.pop("vs_" + name), results.pop("swap_" + name)
        results["match_" + name] = {
            k: [(a + b) / 2 for a, b in zip(left[k], right[k], strict=True)]
            for k in left
        }
    return results


def summarize(fits, *, repeats=32768):
    means, by_fit = {}, {}
    for case in fits[0]:
        means[case] = {}
        for name in fits[0][case]:
            v = torch.tensor([r[case][name] for r in fits], dtype=torch.float64)
            by_fit[case, name] = v
            means[case][name] = v.mean(0).tolist()
    trials = {}
    for name in OPPONENTS:
        match = "match_" + name
        trials[match] = by_fit[match, "advantage"]
        for metric in (
            "births",
            "resident_ticks",
            "size",
            "occupied",
            "only",
            "effort",
            "gain",
            "harm",
        ):
            trials[match + "." + metric] = (
                by_fit[match, "first." + metric] - by_fit[match, "second." + metric]
            )
    for name in ALL:
        trials["neutral_" + name] = by_fit[name, "advantage"]
    comparisons = [("visible", name) for name in OPPONENTS]
    for optic in ("dark", "transparent"):
        comparisons.extend(
            [
                ("visible", f"{optic}_under_{optic}"),
                ("visible", f"visible_under_{optic}"),
                (optic, f"{optic}_under_{optic}"),
                (f"visible_under_{optic}", f"{optic}_under_{optic}"),
            ]
        )
    for a, b in comparisons:
        for metric in MEASURES:
            trials[f"{a}_minus_{b}.{metric}"] = by_fit[a, metric] - by_fit[b, metric]
    return {
        "means": means,
        "intervals": paired_curves(trials, seed=BOOT, repeats=repeats),
    }


def models(root, source, seed, actors, device, protocol=r.DEFAULT):
    prior = seed - 3000
    brains = {}
    hashes = {}
    for name in actors:
        if name == "transfer":
            brains[name] = escape.read(source, "history", prior, device=device)
            path = source / f"history-{prior}.json.gz"
        else:
            brains[name] = r.read(
                root, seed, name, device=device, source=source, protocol=protocol
            )
            path = root / f"{name}-{seed}.json.gz"
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return brains, hashes


def study(
    out,
    device="cpu",
    *,
    root=Path("runs/residents"),
    source=c.ROOT,
    design=DEFAULT,
    seeds=r.SEEDS,
    actors=ALL,
    protocol=r.DEFAULT,
    resume=False,
    audit=False,
):
    cases = treatments(actors)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct training seeds")
    fits = []
    for seed in seeds:
        start = monotonic()
        world_seed = design.seed + r.SEEDS.index(seed)
        brains, hashes = models(
            root, source, seed, actors, "cpu" if audit else device, protocol
        )
        results = {}
        for name, trial in cases.items():
            settings = {
                "seed": seed,
                "world_seed": world_seed,
                "ticks": list(design.schedule),
                "worlds": design.worlds,
                "population": asdict(design.population),
                "habitat": asdict(c.BASE),
                "treatment": asdict(trial),
                "counts": list(c.COUNTS),
                "controllers": {k: hashes[k] for k in (trial.first, trial.second) if k},
            }
            path = out / f"{name}-{seed}.json.gz"
            reuse = audit or (resume and path.exists())
            if reuse:
                data = load(path)
                if data["settings"] != settings:
                    raise ValueError("A controller or competition setting changed")
            else:
                engine = assemble(brains, trial, design).to(device)
                data = {
                    "settings": settings,
                    "torch": str(torch.__version__),
                    "device": str(device),
                    "results": c.measure(engine, world_seed, design),
                }
            result = data["results"]
            metrics = c.inspect(result, design)["means"]
            if not reuse:
                save(path, data)
            results[name] = result
            print(
                seed,
                name,
                "advantage",
                round(metrics["advantage"][-1], 4),
                "ticks",
                round(metrics["resident_ticks"][-1], 1),
                "extinct",
                round(metrics["extinct"][-1], 4),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        if set(actors) == set(ALL):
            fits.append(combine(results, design))
    if fits and tuple(seeds) == r.SEEDS and design == DEFAULT and protocol == r.DEFAULT:
        report = {
            "seeds": list(seeds),
            "ticks": list(design.schedule),
            "pilot": fits[0],
            "main": summarize(fits[1:]),
        }
        path = out / "summary.json"
        if audit:
            if load(path) != report:
                raise ValueError("Summary differs from the measured lineages")
        else:
            save(path, report)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/residents-eval"))
    p.add_argument("--root", type=Path, default=Path("runs/residents"))
    p.add_argument("--source", type=Path, default=c.ROOT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", choices=r.SEEDS, default=r.SEEDS)
    p.add_argument("--actors", nargs="+", choices=ALL, default=ALL)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
