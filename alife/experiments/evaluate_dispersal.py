"""Paired tests of movement and survival in evolving groups of individuals."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.core import RandomStream, gather
from alife.experiments.archive import load, save
from alife.experiments.dispersal import (
    ATTACK,
    PLACEMENT,
    SEEDS,
    Selection,
    community,
    read,
    tag,
)
from alife.experiments.group_tests import Test, lethal, movement

# Evolution regime, eye during the test, random placement in the test.
CASES = {
    "usual": ("intact", "intact", False),
    "masked": ("intact", "occluded", False),
    "scrambled": ("intact", "scrambled", False),
    "reshuffled": ("intact", "intact", True),
    "blind": ("occluded", "occluded", False),
    "blind_reshuffled": ("occluded", "occluded", True),
    "drift": ("drift", "intact", False),
}


@dataclass(frozen=True)
class Assay:
    repeats: int = 8
    steps: int = 192
    burn_in: int = 96
    every: int = 6
    radius: float = 0.65
    seed: int = 106019
    bootstrap_seed: int = 106501

    def __post_init__(self):
        if not 1 <= self.repeats <= 100:
            raise ValueError("Use one to 100 independent trials per group")
        self.make(1, 0, 0)

    def make(self, worlds, block, trial):
        return Test(
            self.seed + 100 * block + trial,
            worlds,
            self.steps,
            self.burn_in,
            self.every,
            self.radius,
        )


def assign(weights, size, seed, shuffle):
    if shuffle:
        order = (
            RandomStream(seed, weights.device, "assay", "reassignment")
            .uniform(*weights.shape[:2])
            .argsort(1)
        )
        weights = gather(weights, order)
    return weights.view(-1, size, weights.shape[-1])


@torch.inference_mode()
def trial(weights, spec, attack, cfg, eye, shuffle):
    arena = spec.habitat(attack)
    members = assign(weights, arena.count, cfg.seed, shuffle)

    def build(a):
        return community(a, members, eye=eye, hidden=spec.hidden)

    return {
        **lethal(build(arena), cfg),
        **movement(build(replace(arena, threat=False)), cfg, diameter=2 * arena.radius),
    }


def measure(weights, spec, attack, assay, block, case):
    _, eye, shuffle = CASES[case]
    n = spec.populations * spec.groups
    data = [
        trial(weights, spec, attack, assay.make(n, block, i), eye, shuffle)
        for i in range(assay.repeats)
    ]
    return {
        k: torch.stack([r[k] for r in data])
        .view(assay.repeats, spec.populations, spec.groups)
        .transpose(0, 1)
        .cpu()
        .tolist()
        for k in data[0]
    }


def reduce_rows(data, spec, assay):
    """Preserve every population. Restrict only local metrics to defined arenas."""
    width = spec.habitat("direct").count
    x = {k: torch.tensor(v, dtype=torch.float64) for k, v in data.items()}
    shape = (spec.populations, assay.repeats, spec.groups)
    if any(v.shape != shape or not v.isfinite().all() for v in x.values()):
        raise ValueError("Bad trial dimensions or values")
    if any(
        x[k].min() < -1e-5 or x[k].max() > 1.00001
        for k in (
            "survival",
            "terminal",
            "translation",
            "polarization",
            "largest_component",
            "overlap_1pct",
            "overlap_10pct",
        )
    ) or (
        (x["survival"] + 1e-6 < x["terminal"]).any()
        or (x["attempts"] < x["captures"]).any()
        or (x["overlap_10pct"] > x["overlap_1pct"]).any()
        or not torch.allclose(
            x["captures"], width * (1 - x["terminal"]), rtol=0, atol=2e-6
        )
        or (x["nearest_distance"] < 0).any()
        or not ((x["local_defined"] == 1) | (x["local_defined"] == 0)).all()
    ):
        raise ValueError("Inconsistent survival or movement")
    x["ticks"] = x["survival"] * assay.steps
    result = {}
    for key, values in x.items():
        if key in ("local_alignment", "local_excess"):
            mask = x["local_defined"]
            count = mask.sum((1, 2))
            avg = (values * mask).sum((1, 2)) / count.clamp_min(1)
            result[key] = [
                v if n else None
                for v, n in zip(avg.tolist(), count.tolist(), strict=True)
            ]
        else:
            result[key] = values.mean((1, 2)).tolist()
    return result


def summarize(rows, assay):
    summary = {}
    for attack in ATTACK:
        current = [r for r in rows if r["attack"] == attack]
        output, comparisons = {}, {}
        for placement in PLACEMENT:
            arms = {}
            by_seed = {r["seed"]: r for r in current if r["placement"] == placement}
            if not by_seed or set(by_seed) != {r["seed"] for r in current}:
                raise ValueError("Matched evolutionary blocks required")
            for case in CASES:
                group = [by_seed[s]["trials"][case] for s in sorted(by_seed)]
                measures = {}
                for k in group[0]:
                    values = [v for m in group for v in m[k]]
                    valid = [x for x in values if x is not None]
                    measures[k] = {
                        "n": len(valid),
                        "mean": sum(valid) / len(valid) if valid else None,
                        "min": min(valid, default=None),
                        "max": max(valid, default=None),
                        "values": values,
                    }
                arms[case] = measures
            output[placement] = arms

        def contrast(left, right, attack=attack):
            field = "polarization" if attack == "direct" else "nearest_distance"
            return {
                k: paired_estimate(
                    [
                        a - b
                        for a, b in zip(
                            left[k]["values"], right[k]["values"], strict=True
                        )
                    ],
                    seed=assay.bootstrap_seed,
                )
                for k in (field, "ticks")
            }

        comparisons["together_minus_dispersed"] = contrast(
            output["together"]["usual"], output["dispersed"]["usual"]
        )
        for key, arms in output.items():
            comparisons[key] = {
                f"usual_minus_{case}": contrast(arms["usual"], arms[case])
                for case in ("blind", "masked", "scrambled", "reshuffled", "drift")
            }
        summary[attack] = {"by_placement": output, "effects": comparisons}
    return summary


def verify_block(packet, spec, assay, block, seed, attack, placement):
    if (
        packet["seed"] != seed
        or packet["attack"] != attack
        or packet["placement"] != placement
        or packet["selection"] != asdict(spec)
        or packet["assay"] != asdict(assay)
        or packet["block"] != block
        or set(packet["trials"]) != set(CASES)
    ):
        raise ValueError("Cohort or assay mismatch")
    return {
        "seed": seed,
        "attack": attack,
        "placement": placement,
        "trials": {
            name: reduce_rows(values, spec, assay)
            for name, values in packet["trials"].items()
        },
    }


def audit(out):
    meta = load(out / "summary.json")
    spec, assay = Selection(**meta["selection"]), Assay(**meta["assay"])
    seeds = meta["seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Invalid block identifiers")
    rows = []
    for block, seed in enumerate(seeds):
        for attack in ATTACK:
            for placement in PLACEMENT:
                packet = load(out / f"{attack}-{placement}-{seed}.json.gz")
                rows.append(
                    verify_block(packet, spec, assay, block, seed, attack, placement)
                )
    if summarize(rows, assay) != meta["summary"]:
        raise ValueError("Summary disagrees with stored movements")
    return len(rows) * spec.populations


def study(root, out, device, *, seeds=SEEDS, assay=Assay(), resume=False):
    rows = []
    selection = None
    start = monotonic()
    for block, seed in enumerate(seeds):
        for attack in ATTACK:
            for placement in PLACEMENT:
                group = {}
                for mode in ("intact", "occluded", "drift"):
                    scenario, eye = (
                        ("drift", "intact") if mode == "drift" else (attack, mode)
                    )
                    w, info = read(root / tag(scenario, eye, placement, seed))
                    if (
                        (info["attack"], info["sight"], info["placement"], info["seed"])
                        != (scenario, eye, placement, seed)
                        or selection is not None
                        and selection != info["selection"]
                    ):
                        raise ValueError("Incompatible selection archives")
                    selection = info["selection"]
                    group[mode] = w.to(device)
                spec = Selection(**selection)
                path = out / f"{attack}-{placement}-{seed}.json.gz"
                if resume and path.exists():
                    packet = load(path)
                else:
                    trials = {}
                    for name, (source, _, _) in CASES.items():
                        trials[name] = measure(
                            group[source], spec, attack, assay, block, name
                        )
                        means = reduce_rows(trials[name], spec, assay)
                        print(
                            seed,
                            attack,
                            placement,
                            name,
                            *[
                                round(sum(means[k]) / spec.populations, 4)
                                for k in ("ticks", "polarization", "nearest_distance")
                            ],
                            "seconds",
                            round(monotonic() - start, 1),
                            flush=True,
                        )
                    packet = {
                        "seed": seed,
                        "block": block,
                        "selection": selection,
                        "attack": attack,
                        "placement": placement,
                        "device": str(device),
                        "torch": str(torch.__version__),
                        "assay": asdict(assay),
                        "trials": trials,
                    }
                    save(path, packet)
                rows.append(
                    verify_block(packet, spec, assay, block, seed, attack, placement)
                )
    save(
        out / "summary.json",
        {
            "selection": selection,
            "assay": asdict(assay),
            "seeds": seeds,
            "summary": summarize(rows, assay),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--root", type=Path, default=Path("runs/dispersal"))
    p.add_argument("--out", type=Path, default=Path("runs/dispersal-eval"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    for name in ("steps", "repeats", "burn_in", "every"):
        p.add_argument(
            "--" + name.replace("_", "-"), type=int, default=getattr(Assay, name)
        )
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        config = Assay(
            steps=args.steps,
            repeats=args.repeats,
            burn_in=args.burn_in,
            every=args.every,
        )
        study(
            args.root,
            args.out,
            args.device,
            seeds=args.seeds,
            assay=config,
            resume=args.resume,
        )
    print("Verified", audit(args.out), "population contexts.")
