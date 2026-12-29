"""Audit the four-way anatomy comparison and summarize paired effects by brain."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from alife.experiments import arms as a
from alife.experiments import roaming as r
from alife.experiments.archive import load

OUT = Path("results/arms")
EFFECTS = (
    ("eight", "double"),
    ("eight", "four"),
    ("double", "four"),
    ("half", "four"),
)
METRICS = (
    "active",
    "first",
    "survivors",
    "starved",
    "injury",
    "both",
    "attempts",
    "food",
    "damage",
)
PRIMARY = "limited_anchor.eight-double.active"


def read(seed, root=OUT, design=a.DESIGN):
    raw = load(root / "traces" / f"{seed}.json.gz")
    expected = a.metadata(seed, design)
    if any(raw[k] != v for k, v in expected.items()):
        raise ValueError("Unmatched network or settings")
    if set(raw["cases"]) != {s + "." + v for s in a.SETTINGS for v in a.CONDITIONS}:
        raise ValueError("Missing control")
    rows = {}
    for key, sample in raw["cases"].items():
        setting, v = key.split(".")
        first = sample["first"]
        if len(first) != design.batches or not all(0 <= x <= 1 for x in first):
            raise ValueError("Invalid first choice summaries")
        if not 0 <= sample["largestError"] < 1e-5:
            raise ValueError("A sampling control did not match")
        batches = sample["batches"]
        values = r.inspect(batches, setting, design)
        for batch in batches:
            commands = r.decode(
                batch["commands"], design, setting, tips=a.CONDITIONS[v][0]
            )
            if list((commands != 0).sum((1, 2)).tolist()) != [
                row[1] for row in batch["counts"]
            ]:
                raise ValueError("Number of meals does not match the choices")
        rows[key] = {
            k: mean(first) if k == "first" else values[k].item() for k in METRICS
        }
        rows[key]["largestError"] = sample["largestError"]
    for v in a.CONDITIONS:
        if len({rows[s + "." + v]["first"] for s in a.SETTINGS}) != 1:
            raise ValueError("Movement or regrowth changed a choice before contact")
    return rows


def summarize(by_net):
    import numpy as np

    if set(by_net) != set(r.SEEDS):
        raise ValueError("Need all eight networks")
    mean_rows = {
        k: {field: mean(by_net[n][k][field] for n in a.FOLLOW) for field in METRICS}
        for k in by_net[r.SEEDS[0]]
    }
    indices = np.random.default_rng(115095).integers(
        len(a.FOLLOW), size=(32768, len(a.FOLLOW))
    )
    effects = {}
    for s in a.SETTINGS:
        for x, y in EFFECTS:
            for field in METRICS:
                key = s + "." + x + "-" + y + "." + field
                values = np.array(
                    [
                        by_net[n][s + "." + x][field] - by_net[n][s + "." + y][field]
                        for n in a.FOLLOW
                    ]
                )
                samples = values[indices].mean(axis=1)
                effects[key] = {
                    "mean": float(values.mean()),
                    "values": values.tolist(),
                    "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
                }
    return {
        "development": list(a.DEVELOPMENT),
        "networks": list(a.FOLLOW),
        "worlds": a.DESIGN.worlds * a.DESIGN.batches,
        "primary": PRIMARY,
        "mean": mean_rows,
        "contrasts": effects,
        "worstError": max(
            rec["largestError"] for net in by_net.values() for rec in net.values()
        ),
    }


def report(root=OUT):
    by_net = {n: read(n, root) for n in r.SEEDS}
    summary = summarize(by_net)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (root / "networks.csv").open("w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            ("network", "development", "world", "body", *METRICS, "largestError")
        )
        for n, rows in by_net.items():
            for key, values in rows.items():
                out.writerow(
                    (
                        n,
                        int(n in a.DEVELOPMENT),
                        *key.split("."),
                        *[values[k] for k in (*METRICS, "largestError")],
                    )
                )
    print(PRIMARY, summary["contrasts"][PRIMARY])
    for key, fields in summary["mean"].items():
        print(
            key, " ".join(f"{k}={v:.5f}" for k, v in fields.items() if k in METRICS[:6])
        )
    print("Maximum difference from explicit copies", summary["worstError"])
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    report(p.parse_args().root)
