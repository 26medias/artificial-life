"""Measure first contact, inheritance, turnover and success in fresh encounters."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments.archive import load, save
from alife.experiments.discovery import (
    DEFAULT,
    MODES,
    SEEDS,
    execute,
    reference_records,
)

BOOT = 139051


def first_true(x):
    """Use -1 at the horizon if the event never happened."""
    t = torch.arange(len(x))[:, None]
    return torch.where(x.any(0), torch.where(x, t, len(x)).amin(0), -1)


def describe(cfg, series):
    contacts = torch.tensor(series["tape"]).sum(-1)
    result = {}
    for label, data in series["checkpoints"].items():
        t = int(label)
        peak = first_true(contacts[:t] * 2 >= cfg.members)
        start = first_true(contacts[:t] > 0)
        if start.tolist() != data["first"] or peak.tolist() != data["major"]:
            raise ValueError("Incorrect first event date")
        if torch.tensor(data["from_first"]).sum(-1).tolist() != data[
            "descendants"
        ] or any(
            (a < 0 and b)
            for a, b in zip(data["first"], data["descendants"], strict=True)
        ):
            raise ValueError("Incorrect descendants of first event")
        rate = torch.tensor(data["test"]).double().mean((0, 2))
        high = rate > 0.5
        line = torch.tensor(data["descendants"])
        x = {
            "first": start.ge(0),
            "major": peak.ge(0),
            "first_date": start,
            "major_date": peak,
            "high": high,
            "rate": rate,
            "lineage": line.gt(0),
            "complete": line.eq(cfg.members),
            "lineage_high": line.gt(0) & high,
            "share": line.double() / cfg.members,
            "founders": torch.tensor(data["founders"]),
            "visible": torch.tensor(data["visible"], dtype=torch.float64),
            "hidden": torch.tensor(data["hidden"], dtype=torch.float64),
        }
        result[label] = {k: v.tolist() for k, v in x.items()}
    return result


def transitions(series, early, late):
    x = torch.tensor(series[early]["high"])
    y = torch.tensor(series[late]["high"])
    return {"retained": x & y, "lost": x & ~y, "gained": ~x & y, "absent": ~x & ~y}


def aggregate(records, seeds, cfg):
    early = str(cfg.generations)
    late = str(4 * cfg.generations)
    pairs = {}
    for mode in MODES:
        for label in records[0][mode]:
            pairs[mode + "_" + label] = {
                key: torch.tensor(
                    [r[mode][label][key] for r in records], dtype=torch.float64
                )
                for key in records[0][mode][label]
            }
    base = pairs["ordinary_" + early]
    miss = pairs["miss_" + early]
    untouched = base["first"] == 0
    if any(not torch.equal(base[k][untouched], miss[k][untouched]) for k in base):
        raise ValueError("A branch with no first contact cannot change")
    if not torch.equal(base["first_date"], miss["first_date"]):
        raise ValueError(
            "Ignoring the first reproductive advantage changed its occurrence"
        )
    changes = {}
    for mode in MODES:
        if mode == "miss":
            continue
        values = [transitions(v[mode], early, late) for v in records]
        changes[mode] = {k: [int(a[k].sum()) for a in values] for k in values[0]}

    def estimate(d):
        return paired_estimate(d.mean(-1), seed=BOOT)

    def contrast(a, b):
        return {
            k: estimate(a[k] - b[k])
            for k in (
                "high",
                "rate",
                "visible",
                "hidden",
                "lineage",
                "share",
                "founders",
            )
        }

    def diff(k):
        first = pairs[k + "_" + early]
        end = pairs[k + "_" + late]
        return {m: end[m] - first[m] for m in first}

    estimates = {"ordinary_minus_miss": contrast(base, miss)}
    for key in ("copy", "double"):
        for label in (early, late):
            estimates["ordinary_minus_" + key + "_" + label] = contrast(
                pairs["ordinary_" + label], pairs[key + "_" + label]
            )
        estimates["time_vs_" + key] = contrast(diff("ordinary"), diff(key))

    def summarize(x):
        return {
            k: {"mean": float(v.mean()), "by_fit": v.mean(-1).tolist()}
            for k, v in x.items()
            if not k.endswith("_date")
        }

    return {
        "seeds": list(seeds),
        "families": records,
        "transitions": changes,
        "statistics": {k: summarize(v) for k, v in pairs.items()},
        "comparisons": estimates,
    }


def study(source, out, *, cfg=DEFAULT, seeds=SEEDS, audit=False):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Count each observer once")
    records = []
    for seed in seeds:
        archive = reference_records(source, seed)
        d = {}
        for mode in MODES:
            result = execute(
                cfg,
                SEEDS.index(seed),
                mode,
                archive,
                out,
                None,
                resume=False,
                audit=True,
            )
            d[mode] = describe(cfg, result)
        records.append(d)
        print(seed, "verified", flush=True)
    summary = aggregate(records, seeds, cfg)
    dest = out / "summary.json"
    if audit:
        if load(dest) != summary:
            raise ValueError("Summary differs from contact archive")
    else:
        save(dest, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("results/resemblance"))
    p.add_argument("--out", type=Path, default=Path("runs/discovery"))
    p.add_argument("--audit", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
