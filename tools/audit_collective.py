"""Recompute primary collective summaries from the archived per-world observations."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from alife.experiments.group_tests import averages, summarize
from alife.experiments.rare import summarize as endpoints


def audit(folder):
    reference = json.loads((folder / "summary.json").read_text())
    worlds = reference["test"]["worlds"]
    computed = []
    for record in reference["records"]:
        name, seed = record["pressure"], record["seed"]
        with gzip.open(folder / f"{name}-{seed}.json.gz", "rt") as file:
            raw = json.load(file)
        if set(raw) != set(record["arms"]):
            raise ValueError(f"Missing comparison for {name} {seed}")
        for conditions in raw.values():
            for metrics in conditions.values():
                if not all(len(v) == worlds for v in metrics.values()):
                    raise ValueError("World count mismatch")
            for survival, terminal in zip(
                conditions["lethal"]["survival"],
                conditions["lethal"]["terminal"],
                strict=True,
            ):
                if not 0 <= terminal <= survival <= 1:
                    raise ValueError("Invalid survival ledger")
        means = {k: averages(v) for k, v in raw.items()}
        if means != record["arms"]:
            raise ValueError(f"Run summary mismatch in {name} {seed}")
        computed.append({"seed": seed, "pressure": name, "arms": means})
    if summarize(computed) != reference["results"]:
        raise ValueError("Training summary mismatch")
    return len(computed), worlds


def audit_rare(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    tests = data["tests"]
    seeds = {cfg["seed"] for cfg in tests}
    lengths = {cfg["steps"] for cfg in tests}
    if len(seeds) != len(tests) or len(lengths) != 1:
        raise ValueError("Need unique batches and matched exposure")
    n = sum(c["worlds"] for c in tests)
    rows = data["records"]
    if any(len(r["ticks"]) != n for r in rows):
        raise ValueError("Missing paired world")
    if endpoints(rows, lengths.pop()) != data["metrics"]:
        raise ValueError("Focal individual metrics differ")
    # Changing the comparator leaves the all-intact trajectory unchanged.
    for seed in {r["seed"] for r in rows}:
        same = [r for r in rows if r["seed"] == seed]
        if len(same) != 2 or {r["filter"] for r in same} != {"occluded", "transparent"}:
            raise ValueError("Need two comparators per fit")
        if any(
            a[3] != b[3]
            for a, b in zip(same[0]["ticks"], same[1]["ticks"], strict=True)
        ):
            raise ValueError("Different all-intact subjects in two comparisons")
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", type=Path, nargs="?", default=Path("results/collective/evaluation")
    )
    folder = p.parse_args().folder
    runs, n = audit(folder)
    print(f"Verified {runs} search results, with {n} held-out worlds per condition.")
    rare = folder.parent / "rare.json.gz"
    if rare.exists():
        print(f"Verified {audit_rare(rare)} matched endpoint worlds for each fit.")
