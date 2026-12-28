"""Frozen-policy response and survival during a live pursuit."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments import motion, navigation
from alife.experiments.archive import load, save
from alife.experiments.pursuer import (
    FIRST,
    REPORTS,
    Encounter,
    calibration,
    test_branches,
)

FAMILIES = {"appearance": navigation.SEEDS, "speed": motion.SEEDS}
SPEEDS = (0.055, 0.085, 0.125)
TURNS = (0.0, 0.18, 0.30, 0.50, 1.0)
MEASURES = (
    "life",
    "survival",
    "injury",
    "next",
    "effort",
    "reserve",
    "turns",
    "approach",
)
BOOT_SEED = 114097


def policy(root, family, seed, device="cpu"):
    directory, prefix = (
        ("navigation", "hybrid") if family == "appearance" else ("motion", "calibrated")
    )
    model, report = navigation.read(
        root / directory / "policies" / f"{prefix}-{seed}.json.gz", device
    )
    if (
        report["seed"] != seed
        or report["method"] != "hybrid"
        or report["fit"]["batches"] != 1000
    ):
        raise ValueError("Incompatible pursuit controller")
    if family == "speed" and report["condition"] != "calibrated":
        raise ValueError("Wrong speed receptor")
    senses = calibration(report["world"])
    if senses.measure_speed != (family == "speed"):
        raise ValueError("Controller and sensory modalities differ")
    return model, senses


def measure(data, cfg):
    if set(data) != set(MEASURES):
        raise ValueError("Incomplete pursuit record")
    z = {k: torch.tensor(v, dtype=torch.float64) for k, v in data.items()}
    if any(v.shape != (cfg.worlds,) or not v.isfinite().all() for v in z.values()):
        raise ValueError("Malformed pursuit observations")
    n = cfg.steps - FIRST - 1
    gaps = cfg.recovery + 1
    life = z["life"]
    live = z["survival"].bool()
    second = z["next"]
    first_possible = FIRST + gaps
    expected = 2.5 - z["effort"] * 0.004 - z["injury"]
    if (
        any((z[k] < 0).any() for k in MEASURES if k != "approach")
        or any(z[k].ne(z[k].round()).any() for k in ("life", "survival", "next"))
        or z["survival"].max() > 1
        or life.max() > n
        or life.min() < 1
        or life[live].ne(n).any()
        or (z["effort"] > life + 1e-5).any()
        or (z["approach"].abs() > cfg.thrust + 1e-6).any()
        or (z["turns"] > life * cfg.turn + 1e-4).any()
        or second.min() < first_possible
        or second.max() > cfg.steps
        or not torch.equal(second.eq(cfg.steps), z["injury"].eq(0))
        or (z["injury"] > 2.50001).any()
        or (z["reserve"] > 0).ne(live).any()
        or not torch.allclose(z["reserve"], expected, rtol=0, atol=3e-5)
        or (life[~live] + FIRST < second[~live] + 2 * gaps).any()
    ):
        raise ValueError("Impossible contact, motion, survival or energy account")
    return {k: float(v.mean()) for k, v in z.items()}


def tag(speed, turn):
    return f"{speed:g}-{turn:g}"


def trial(model, senses, base):
    records = {}
    for speed in SPEEDS:
        for turn in TURNS:
            cfg = Encounter(speed=speed, turn=turn, worlds=base.worlds, seed=base.seed)
            series = test_branches(model, senses, cfg, next(model.parameters()).device)
            records[tag(speed, turn)] = {
                key: {name: x.cpu().tolist() for name, x in data.items()}
                for key, data in series.items()
            }
    return records


def verify(item, family, seed, base):
    records = item["trials"]
    if (item["family"], item["seed"], item["design"]) != (
        family,
        seed,
        asdict(base),
    ) or set(records) != {tag(s, t) for s in SPEEDS for t in TURNS}:
        raise ValueError("Incomplete turn or speed test")
    output = {}
    for speed in SPEEDS:
        for turn in TURNS:
            cfg = Encounter(speed=speed, turn=turn, worlds=base.worlds, seed=base.seed)
            key = tag(speed, turn)
            if set(records[key]) != set(REPORTS):
                raise ValueError("Missing paired injuries")
            output[key] = {
                report: measure(v, cfg) for report, v in records[key].items()
            }
    return {"family": family, "seed": seed, "cases": output}


def summarize(records):
    families = {}
    for family in dict.fromkeys(r["family"] for r in records):
        fits = [r["cases"] for r in records if r["family"] == family]
        table = {
            key: {
                c: {k: sum(v[key][c][k] for v in fits) / len(fits) for k in MEASURES}
                for c in REPORTS
            }
            for key in fits[0]
        }
        effects = {}

        def estimate(x):
            return paired_estimate(x, seed=BOOT_SEED)

        for control in REPORTS[1:]:
            for metric in ("life", "approach", "survival", "next"):
                diff = {}
                for speed in SPEEDS[1:]:
                    slot = tag(speed, 0.5)
                    diff[speed] = [
                        v[slot]["accurate"][metric] - v[slot][control][metric]
                        for v in fits
                    ]
                    effects[f"{control}_{metric}_{speed:g}"] = estimate(diff[speed])
                effects[f"{control}_{metric}_interaction"] = estimate(
                    [a - b for a, b in zip(diff[0.085], diff[0.125], strict=True)]
                )
        families[family] = {"means": table, "effects": effects}
    return families


def study(
    root,
    out,
    device="cpu",
    *,
    families=tuple(FAMILIES),
    worlds=512,
    resume=False,
    audit=False,
):
    if audit:
        meta = load(out / "summary.json")
        families = meta["families"]
        worlds = meta["worlds"]
    if not families or len(set(families)) != len(families):
        raise ValueError("Expected distinct families")
    records = []
    base = Encounter(worlds=worlds, seed=114071)
    origin = monotonic()
    for family in families:
        for seed in FAMILIES[family]:
            path = out / f"{family}-{seed}.json.gz"
            cached = audit or (resume and path.exists())
            if cached:
                item = load(path)
            else:
                model, senses = policy(root, family, seed, device)
                item = {
                    "family": family,
                    "seed": seed,
                    "design": asdict(base),
                    "torch": str(torch.__version__),
                    "device": str(device),
                    "trials": trial(model, senses, base),
                }
            report = verify(item, family, seed, base)
            if not cached:
                save(path, item)
            records.append(report)
            print(
                family,
                seed,
                *[
                    round(report["cases"][tag(s, 0.5)][k]["life"], 3)
                    for s in SPEEDS[1:]
                    for k in REPORTS
                ],
                "s",
                round(monotonic() - origin, 2),
                flush=True,
            )
    summary = {
        "families": list(families),
        "worlds": worlds,
        "records": records,
        "summary": summarize(records),
    }
    if audit:
        if summary != meta:
            raise ValueError("Summary disagrees with individual pursuit histories")
    else:
        save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("runs/pursuer"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=512)
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=tuple(FAMILIES))
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    summary = study(
        args.root,
        args.out,
        args.device,
        families=args.families,
        worlds=args.worlds,
        resume=args.resume,
        audit=args.audit,
    )
    print("Checked", len(summary["records"]), "controllers.")
