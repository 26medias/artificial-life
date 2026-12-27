"""Check progression, counterfactual arithmetic and seed summaries."""

import argparse
import json
import math
from pathlib import Path

from alife.experiments.retention import aggregate


def audit(data):
    rows = {(r["seed"], r["store"]): r for r in data["records"]}
    if len(rows) != len(data["records"]):
        raise ValueError("Duplicate policy")
    for (seed, store), row in rows.items():
        if any((seed, name) not in rows for name in data["stores"]):
            raise ValueError(f"Incomplete store comparison for seed {seed}")
        reference = rows[seed, "recent5"]
        if reference["budget"]["parameters"] != row["budget"]["parameters"]:
            raise ValueError("Parameter counts changed")
        for key, m in row["measures"].items():
            value = m["mean"]
            if not (-1 <= value <= 1 and m["se"] >= 0 and m["paired_se"] >= 0):
                raise ValueError(f"Invalid probability, score or uncertainty in {key}")
            base = reference["measures"][key]["mean"]
            if abs(value - base - m["change"]) > 1e-6:
                raise ValueError(f"Incorrect contrast for {store}, {key}")
        for name, cfg in data["cases"].items():
            series = row["curves"][name]
            if len(series) != cfg["steps"] or not all(-1 <= v <= 1 for v in series):
                raise ValueError("Invalid trial history")
            segments = {"net": series}
            if name.startswith("reverse"):
                segments.update(
                    before=series[32:48], after=series[48:56], late=series[-16:]
                )
            for phase, segment in segments.items():
                value = row["measures"][f"{phase}/{name}"]["mean"]
                if not math.isclose(sum(segment) / len(segment), value, abs_tol=1e-6):
                    raise ValueError(f"Incorrect phase {phase} of {name}")
    if aggregate(data["records"]) != data["summary"]:
        raise ValueError("Summary differs from seed records")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", type=Path, nargs="?", default=Path("results/retention/summary.json")
    )
    data = json.loads(parser.parse_args().file.read_text())
    print(f"Verified {audit(data)} policy and memory combinations.")
