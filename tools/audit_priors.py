"""Recompute cue and distinct-material contrasts from paired encounter ledgers."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from alife.experiments.approach import paired
from alife.experiments.evaluate_navigation import ledger_metrics
from alife.experiments.priors import LAWS, ORDERS, summary
from alife.habitats.encounters import Passage
from tools.audit_navigation import check


def verify_arm(raw, reference, n, *, intact):
    metrics = {"contact", "radial"} if intact else {"contact"}
    if set(raw) != metrics:
        raise ValueError("Missing observation")
    for metric, pairs in raw.items():
        if set(pairs) != {"familiar", "novel", *ORDERS}:
            raise ValueError("Missing order")
        data = {k: torch.tensor(x, dtype=torch.float) for k, x in pairs.items()}
        for x in data.values():
            if x.shape != (2, n) or not x.isfinite().all() or x.abs().max() > 1.00001:
                raise ValueError("Bad probe dimensions or value")
            if metric == "contact" and not ((x == 0) | (x == 1)).all():
                raise ValueError("Contact must be binary")
        data["different_counts"] = torch.stack([data[k] for k in ORDERS]).mean(0)
        for k, v in data.items():
            if k in ("familiar", "novel"):
                labels = ("after_gain", "after_harm")
            else:
                labels = ("benefit_repeated", "harm_repeated")
            expected = reference["orders"][k] if k in ORDERS else reference[k]
            # For a single metric we can use the original paired estimator.
            measured = paired(v).tolist()
            for label, value in zip(
                (*labels, "difference", "paired_se"), measured, strict=True
            ):
                check(expected[metric][label], value, f"{k} {metric} {label}")


def audit(path, ledgers):
    data = json.loads(path.read_text())
    n = data["worlds"]
    if (
        n < 2
        or data["summary"] != summary(data["records"])
        or tuple(data["orders"]) != ORDERS
    ):
        raise ValueError("Malformed summary or order list")
    seen = set()
    for row in data["records"]:
        name = f"{row['prior']}-{row['seed']}"
        if name in seen:
            raise ValueError("Duplicate fit")
        seen.add(name)
        with gzip.open(ledgers / f"{name}.json.gz", "rt") as f:
            raw = json.load(f)
        if raw["probes"].keys() != row["probes"].keys() or set(raw["free"]) != set(
            LAWS
        ):
            raise ValueError("Unexpected case")
        for key, counts in raw["free"].items():
            x = torch.tensor(counts)
            cfg = Passage(**data["environments"][key])
            if (
                x.shape != (n, 3)
                or (x < 0).any()
                or x[:, 2].max() > cfg.steps
                or x[:, :2].sum(1).max() > cfg.surfaces + cfg.releases - 1
            ):
                raise ValueError("Invalid free behavior")
            for m, v in ledger_metrics(x, cfg).items():
                check(row["free"][key][m], v, m)
            check(
                row["free"][key]["net"], sum(row["free"][key]["curve"]), "net over time"
            )
        for arm, probe in raw["probes"].items():
            verify_arm(probe, row["probes"][arm], n, intact=arm == "intact")
    return len(seen), n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "path", type=Path, nargs="?", default=Path("results/priors/summary.json")
    )
    p.add_argument("--ledgers", type=Path)
    args = p.parse_args()
    count, n = audit(args.path, args.ledgers or args.path.parent / "ledgers")
    print(
        f"Verified {count} training runs in {n} worlds per case and six matched orders."
    )
