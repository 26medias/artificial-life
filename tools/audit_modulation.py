"""Rebuild the reported contrasts from every stored time series and check fits."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from alife.experiments.evaluate_adaptation import describe
from alife.experiments.evaluate_modulation import summarize


def audit(path, policies, earlier=None):
    data = json.loads(path.read_text())
    rows = data["records"]
    if summarize(rows) != data["summary"]:
        raise ValueError("Aggregate mismatch")
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training seeds")
    largest = 0.0
    for row in rows:
        if (
            row["best"]
            != data["constants"][row["calibration"].index(max(row["calibration"]))]
        ):
            raise ValueError("Constant chosen outside calibration")
        for name, cfg in data["tests"].items():
            c = row["cases"][name]
            for series in c["net"].values():
                if len(series) != cfg["steps"] or not all(-1 <= v <= 1 for v in series):
                    raise ValueError("Invalid net benefit curve")
            for key, measured in c["scores"].items():
                left, _, right = key.partition("-")
                value = mean(c["net"][left])
                if right:
                    value -= mean(c["net"][right])
                if abs(value - measured) > 1e-6:
                    raise ValueError("Invalid contrast")
            for signal in c["regulation"].values():
                if len(signal["multiplier"]) != cfg["steps"] or not all(
                    0 <= v <= 1 for v in signal["multiplier"]
                ):
                    raise ValueError("Invalid memory strength")
        for kind, violations in row["violations"].items():
            for x in violations.values():
                if abs(x["reverse"] - x["repeat"] - x["difference"]) > 1e-6:
                    raise ValueError("Contradiction effect mismatch")
            file = f"{kind}-{row['seed']}.json.gz"
            with gzip.open(policies / file, "rt") as inp:
                report = json.load(inp)["summary"]
            if (
                report["curve"][-1]["batch"] != report["config"]["batches"]
                or report["kind"] != kind
                or report["seed"] != row["seed"]
            ):
                raise ValueError("Wrong checkpoint")
            if earlier is not None and kind != "fitted":
                with gzip.open(earlier / file, "rt") as inp:
                    previous = json.load(inp)["summary"]["curve"]
                for cur, old in zip(
                    report["curve"][: len(previous)], previous, strict=True
                ):
                    largest = max(largest, abs(cur["net"] - old["net"]))
    channels = path.parent / "channels.json"
    if channels.exists():
        evidence = json.loads(channels.read_text())
        for kind, values in evidence["summary"].items():
            runs = [r["cases"] for r in evidence["records"] if r["kind"] == kind]
            for name, stats in values.items():
                scores = [v[name]["scores"] for v in runs]
                for row in scores:
                    for key in ("first", "second", "both"):
                        if abs(row["intact"] - row[key] - row["loss_" + key]) > 1e-6:
                            raise ValueError("Substitution effect mismatch")
                if {k: describe([x[k] for x in scores]) for k in scores[0]} != stats:
                    raise ValueError("Level comparison summary mismatch")
        print(f"Verified {len(evidence['records'])} channel interventions.")
    print(f"Verified {len(rows)} paired fits and {len(data['tests'])} cases.")
    if earlier is not None:
        print("Largest absolute difference in early training net benefit", largest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, nargs="?", default=Path("results/modulation")
    )
    p.add_argument("--earlier", type=Path)
    a = p.parse_args()
    audit(a.directory / "summary.json", a.directory / "policies", a.earlier)
