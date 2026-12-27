"""Recompute primary collective summaries from the archived per-world observations."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from alife.experiments.group_tests import averages, summarize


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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", type=Path, nargs="?", default=Path("results/collective/evaluation")
    )
    runs, n = audit(p.parse_args().folder)
    print(f"Verified {runs} search results, with {n} held-out worlds per condition.")
