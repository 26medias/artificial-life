"""The same warning before, during and after reinforcement learning."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools import paired_returns as p
from tools.swim_checkpoints import BATCHES
from tools.swim_checkpoints import OUT as ARCHIVE

ROOT = Path("results/swimming")
FIRST = 42001
SCRIPT = "tools/swim_trials.cjs"


def summarize(seed, record, training):
    stages = record["rows"]
    if (
        record["policy"] != seed
        or record["first"] != FIRST
        or record["count"] != 256
        or set(stages) != {str(i) for i in BATCHES}
    ):
        raise ValueError("Expected every stage on the designated ponds")
    rows = []
    for n in BATCHES:
        draws = stages[str(n)]
        if len(draws) != 256 or any(len(r) != 4 for r in draws):
            raise ValueError("Incomplete paired stage")
        a, b = p.outcomes([r[:2] for r in draws]).T
        motion = np.array([r[2:] for r in draws])
        if not np.isfinite(motion).all() or (np.abs(motion) > 1.000001).any():
            raise ValueError("Impossible first movement request")
        keep, erased = motion.mean(axis=0)
        rows.append(
            {
                "network": seed,
                "updates": n,
                "alive": training["alive"][n // training["interval"] - 1]
                if n
                else None,
                **p.pairs(a, b),
                "outward_a": float(keep),
                "outward_b": float(erased),
                "outward_change": float(keep - erased),
            }
        )
    return rows


def changes(rows):
    a, b = (next(r for r in rows if r["updates"] == n) for n in (400, 1200))
    higher = lower = more_erased = less_kept = both = 0
    for previous, current in zip(rows[1:-1], rows[2:], strict=True):
        if current["alive"] > previous["alive"]:
            higher += 1
            if current["difference_points"] < previous["difference_points"]:
                lower += 1
                more = current["b"] > previous["b"]
                less = current["a"] < previous["a"]
                more_erased += more
                less_kept += less
                both += more and less
    return {
        "network": a["network"],
        "early_steps": a["alive"],
        "late_steps": b["alive"],
        "more_steps": b["alive"] - a["alive"],
        "early_points": a["difference_points"],
        "late_points": b["difference_points"],
        "change_points": b["difference_points"] - a["difference_points"],
        "higher_training_score": higher,
        "smaller_memory_effect": lower,
        "erased_improved": more_erased,
        "intact_declined": less_kept,
        "both_changes": both,
    }


def analyze(records, archive=ARCHIVE):
    rows, by_run, tables = [], [], {}
    for seed, record in zip(p.SEEDS, records, strict=True):
        training = load(archive / f"{seed}.json")["training"]
        stages = summarize(seed, record, training)
        tables[str(seed)] = {
            str(row["updates"]): [
                row[k] for k in ("only_a", "only_b", "both", "neither")
            ]
            for row in stages
        }
        rows.extend(stages)
        by_run.append(changes(stages))
    follow = by_run[1:]
    metrics = {
        "primary": p.estimate([r["change_points"] for r in follow], 363019),
        "steps": p.estimate([r["more_steps"] for r in follow], 363019),
        "follow_up": [r["network"] for r in follow],
        "adjacent": {
            k: sum(r[k] for r in follow)
            for k in (
                "higher_training_score",
                "smaller_memory_effect",
                "erased_improved",
                "intact_declined",
                "both_changes",
            )
        },
        "stages": [],
    }
    for n in BATCHES:
        group = [r for r in rows if r["network"] != p.SEEDS[0] and r["updates"] == n]
        metrics["stages"].append(
            {
                "updates": n,
                "alive": float(np.mean([r["alive"] for r in group])) if n else None,
                **{
                    k: sum(r[k] for r in group)
                    for k in ("only_a", "only_b", "both", "neither", "a", "b")
                },
                **{
                    k: float(np.mean([r[k] for r in group]))
                    for k in (
                        "difference_points",
                        "outward_a",
                        "outward_b",
                        "outward_change",
                    )
                },
            }
        )
    return rows, by_run, tables, metrics


def main():
    args = p.options(argparse.ArgumentParser(description=__doc__), ROOT)
    records = p.inputs(args, args.root, SCRIPT, FIRST)
    rows, runs, counts, metrics = analyze(records)
    p.store(args.root / "trials.json.gz", records, args.check)
    p.table(args.root / "stages.csv", rows, args.check)
    p.table(args.root / "changes.csv", runs, args.check)
    p.store(args.root / "summary.json", metrics, args.check)
    p.store(args.web / "swimming-results.json", counts, args.check)
    print(len(rows), "stages", sum(r["a"] + r["b"] for r in rows), "escapes")
    print(metrics["primary"], metrics["steps"], metrics["adjacent"])


if __name__ == "__main__":
    main()
