"""Recompute movement outcomes and primary paired contrasts from raw histories."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from alife.experiments.approach import Probe, summarize
from alife.experiments.evaluate_navigation import aggregate, ledger_metrics
from alife.habitats.encounters import Passage


def check(a, b, detail):
    if not abs(a - b) <= 1e-6:
        raise ValueError(f"Mismatch in {detail}: {a} and {b}")


def audit(root):
    data = json.loads((root / "summary.json").read_text())
    n = data["worlds"]
    if aggregate(data["records"]) != data["summary"]:
        raise ValueError("Seed summaries differ")
    for record in data["records"]:
        path = root / f"{record['method']}-{record['seed']}.json.gz"
        with gzip.open(path, "rt") as f:
            raw = json.load(f)
        for category in ("cases", "controls"):
            if raw[category].keys() != record[category].keys():
                raise ValueError("Missing case")
            for name, measure in record[category].items():
                cfg = Passage(
                    **data["configs"][name if category == "cases" else "standard"]
                )
                ledger = torch.tensor(raw[category][name])
                if (
                    ledger.shape != (n, 3)
                    or (ledger < 0).any()
                    or ledger[:, 2].max() > cfg.steps
                ):
                    raise ValueError("Invalid movement counts")
                if (
                    ledger[:, 0] + ledger[:, 1]
                ).max() > cfg.surfaces - 1 + cfg.releases:
                    raise ValueError("More encounters than released surfaces")
                summary = ledger_metrics(ledger, cfg)
                for k, v in summary.items():
                    check(measure[k], v, k)
                check(measure["net"], sum(measure["curve"]), "net over time")
        probe = {
            k: {z: torch.tensor(x) for z, x in v.items()}
            for k, v in raw["probe"].items()
        }
        for run in probe.values():
            if run["contact"].shape != (2, n) or not torch.equal(
                run["contact"], (run["time"] <= Probe.horizon).float()
            ):
                raise ValueError("Time and contact disagree")
            if run["time"].min() < 1 or run["time"].max() > Probe.horizon + 1:
                raise ValueError("Invalid time")
        a, b = probe["familiar_8"], probe["novel_8"]
        probe["specificity"] = {z: a[z] - b[z] for z in a}
        for k, v in probe.items():
            reference = record["probe"][k]
            for metric, values in summarize(v).items():
                for key, value in values.items():
                    check(value, reference[metric][key], metric + " " + key)
    return len(data["records"]), n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=Path("results/navigation/evaluation")
    )
    total, n = audit(p.parse_args().root)
    print(f"Verified {total} controller evaluations in {n} worlds per case.")
