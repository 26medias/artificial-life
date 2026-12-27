"""Rebuild movement scores and rule-switch responses from individual worlds."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from alife.experiments.approach import summarize
from alife.experiments.conflict import SIGNS, TESTS, TestCue, diagnostic
from alife.experiments.evaluate_motion import axes, configurations, describe
from alife.experiments.evaluate_navigation import ledger_metrics
from alife.habitats.encounters import Passage
from tools.audit_navigation import check


def verify(raw, reference, worlds, multiple, detail):
    if set(raw) != set(reference["cells"]):
        raise ValueError("Missing comparison cell")
    values = {}
    for cell, row in raw.items():
        if set(row) != ({"contact", "radial"} if detail else {"contact"}):
            raise ValueError("Incomplete measurement")
        data = {k: torch.tensor(v, dtype=torch.float) for k, v in row.items()}
        for k, x in data.items():
            if (
                x.shape != (2, worlds)
                or not x.isfinite().all()
                or x.abs().max() > 1.00001
            ):
                raise ValueError("Corrupt paired measurement")
            if k == "contact" and not ((x == 0) | (x == 1)).all():
                raise ValueError("Invalid contact indicator")
        for k, measure in summarize(data).items():
            if multiple:
                measure["material_history"] = measure.pop("after_gain")
                measure["motion_history"] = measure.pop("after_harm")
            for item, v in measure.items():
                check(reference["cells"][cell][k][item], v, item)
        key = tuple(cell.split("."))
        values[(key[0], TestCue(*key[1:])) if multiple else key] = data
    if multiple and set(values) != {(s, k) for s in SIGNS for k in TESTS}:
        raise ValueError("Incomplete evidence history")
    results = describe(diagnostic(values) if multiple else axes(values))
    for metric, tests in results.items():
        for test, pair in tests.items():
            for k, v in pair.items():
                check(reference["scores"][metric][test][k], v, f"{metric} {test} {k}")


def audit(root):
    data = json.loads((root / "summary.json").read_text())
    n = data["worlds"]
    seen = set()
    if n < 2:
        raise ValueError("Not enough samples")
    for row in data["records"]:
        key = f"{row['design']}-{row['seed']}"
        if key in seen:
            raise ValueError("Duplicate policy")
        seen.add(key)
        cfg = Passage(**data["conditions"][row["design"]])
        with gzip.open(root / f"{key}.json.gz", "rt") as f:
            raw = json.load(f)
        for name, target in configurations(cfg).items():
            counts = torch.tensor(raw["free"][name])
            if (
                counts.shape != (n, 3)
                or (counts < 0).any()
                or counts[:, 2].max() > target.steps
                or counts[:, :2].sum(1).max() > target.surfaces - 1 + target.releases
            ):
                raise ValueError("Invalid physical counts")
            expected = row["free"][name]
            check(expected["net"], sum(expected["curve"]), "net over time")
            for k, v in ledger_metrics(counts, target).items():
                check(expected[k], v, name + " " + k)
        for phase in ("single", "six"):
            if set(row[phase]) != set(raw[phase]) or "intact" not in raw[phase]:
                raise ValueError("Missing condition")
            for arm, ledger in raw[phase].items():
                verify(ledger, row[phase][arm], n, phase == "six", arm == "intact")
    return len(seen), n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=Path("results/motion/evaluation")
    )
    count, worlds = audit(p.parse_args().root)
    print(f"Verified {count} policies with {worlds} paired worlds per condition.")
