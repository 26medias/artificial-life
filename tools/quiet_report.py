"""Give swimmers extra decisions before or after the same brief first encounter."""

import argparse
from pathlib import Path

import numpy as np

from tools import paired_returns as p

FIRST = 44001
ROOT = Path("results/second-chances/wait")
SCRIPT = "tools/quiet_returns.cjs"
MODES = ("short", "before", "beforeRestored", "after", "afterRestored")


def summarize(seed, batch):
    data = batch["rows"]
    if (
        batch["policy"] != seed
        or batch["first"] != FIRST
        or batch["count"] != 256
        or [r["seed"] for r in data] != list(range(FIRST, FIRST + 256))
        or any(set(r) != {"seed", *MODES} for r in data)
    ):
        raise ValueError("Check network, stage and paired worlds")
    measurements = {}
    rows = []
    counts = {}
    for mode in MODES:
        cases = [r[mode] for r in data]
        pushes = np.array([r["outward"] for r in cases])
        signals = np.array([r["signals"] for r in cases])
        if (
            signals.shape != (len(data), 4)
            or not np.isfinite(signals).all()
            or (signals < 0).any()
            or (signals > 1).any()
        ):
            raise ValueError("Invalid concentrations")
        if not np.isfinite(pushes).all() or (np.abs(pushes) > 1.000001).any():
            raise ValueError("Invalid first request")
        outcomes = p.outcomes([r["step"] for r in cases])
        measurements[mode] = outcomes
        counts[mode] = int(outcomes.sum())
        rows.append(
            {
                "network": seed,
                "delay": mode,
                "escapes": int(outcomes.sum()),
                "outward": float(pushes.mean()),
                **{f"signal{i + 1}": float(v) for i, v in enumerate(signals.mean(0))},
            }
        )
        if mode.endswith("Restored"):
            base = mode.removesuffix("Restored")
            if any(
                r[mode]["signals"] != r[base]["signals"][:3] + r["short"]["signals"][3:]
                for r in data
            ):
                raise ValueError("Change only concentration 4")
    comparisons = {}
    for a, b in [
        ("short", "before"),
        ("short", "after"),
        ("before", "after"),
        ("beforeRestored", "before"),
        ("afterRestored", "after"),
    ]:
        comparisons[f"{a}_{b}"] = p.pairs(measurements[a], measurements[b])
    return rows, counts, comparisons


def analyze(data):
    rows, counts, contrasts = [], {}, {}
    for seed, batch in zip(p.SEEDS, data, strict=True):
        r, totals, stats = summarize(seed, batch)
        rows.extend(r)
        counts[str(seed)] = totals
        contrasts[str(seed)] = stats
    return rows, counts, contrasts


def main():
    args = p.options(argparse.ArgumentParser(description=__doc__), ROOT)
    records = p.inputs(args, args.root, SCRIPT, FIRST)
    rows, counts, comparisons = analyze(records)
    p.store(args.root / "trials.json.gz", records, args.check)
    p.table(args.root / "conditions.csv", rows, args.check)
    p.store(args.root / "summary.json", comparisons, args.check)
    p.store(args.web / "quiet-returns.json", counts, args.check)
    print(counts["197017"])
    print(comparisons["197017"]["before_after"])


if __name__ == "__main__":
    main()
