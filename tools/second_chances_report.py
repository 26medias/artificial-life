"""Compare two histories with the same biter, holding the receiving world fixed."""

import argparse
from pathlib import Path

import numpy as np

from tools import paired_returns as p

MODES = (
    "keep",
    "signals",
    "book",
    "body",
    "both",
    "one",
    "two",
    "three",
    "four",
    "delete",
)
SOURCES = ("isolated", "pond")
FIRST = 43001
ROOT = Path("results/second-chances")
SCRIPT = "examples/second-chances.cjs"


def summarize(seed, record):
    worlds = record["rows"]
    if (
        record["policy"] != seed
        or record["first"] != FIRST
        or record["count"] != 256
        or [w["seed"] for w in worlds] != list(range(FIRST, FIRST + 256))
        or any(type(w["eligible"]) is not bool for w in worlds)
    ):
        raise ValueError("Expected all paired ponds")
    usable = [w for w in worlds if w["eligible"]]
    if not usable or any(
        w.keys() != {"seed", "eligible"} for w in worlds if not w["eligible"]
    ):
        raise ValueError("Check eligibility")
    excluded = [w["seed"] for w in worlds if not w["eligible"]]
    rows = []
    counts = {}
    for source in SOURCES:
        results = [w[source] for w in usable]
        for r in results:
            readings = np.array([r["energy"], r["health"], *r["signals"]])
            if (
                set(r["results"]) != set(MODES)
                or len(readings) != 6
                or not np.isfinite(readings).all()
                or (readings < 0).any()
                or (readings > 1).any()
                or (source == "isolated" and (readings[:2] != 0.65).any())
            ):
                raise ValueError(
                    "Expected complete interventions and physical readings"
                )
        values = {k: p.outcomes([r["results"][k] for r in results]) for k in MODES}
        for k, v in values.items():
            rows.append(
                {
                    "network": seed,
                    "history": source,
                    "n": len(usable),
                    "exchange": k,
                    **p.pairs(values["keep"], v),
                }
            )
        counts[source] = {k: int(v.sum()) for k, v in values.items()}
    return rows, {**counts, "n": len(usable), "excluded": excluded}


def analyze(records):
    rows, tables = [], {}
    for seed, record in zip(p.SEEDS, records, strict=True):
        group, counts = summarize(seed, record)
        rows.extend(group)
        tables[str(seed)] = counts
    follow = p.SEEDS[2:]
    result = {
        "discovery": p.SEEDS[1],
        "development": p.SEEDS[0],
        "follow_up": list(follow),
    }
    for source in SOURCES:
        result[source] = {}
        for mode in MODES:
            sample = [
                r
                for r in rows
                if r["history"] == source
                and r["exchange"] == mode
                and r["network"] in follow
            ]
            result[source][mode] = {
                **p.estimate([r["difference_points"] for r in sample], 363021),
                "escapes_percent": float(
                    np.mean([r["b"] * 100 / r["n"] for r in sample])
                ),
            }
    return rows, tables, result


def main():
    args = p.options(argparse.ArgumentParser(description=__doc__), ROOT)
    records = p.inputs(args, args.root, SCRIPT, FIRST)
    rows, tables, metrics = analyze(records)
    p.store(args.root / "trials.json.gz", records, args.check)
    p.table(args.root / "paired.csv", rows, args.check)
    p.store(args.root / "summary.json", metrics, args.check)
    p.store(args.web / "second-chances.json", tables, args.check)
    print(tables["197017"])
    print("Transfer", metrics["isolated"]["signals"])


if __name__ == "__main__":
    main()
