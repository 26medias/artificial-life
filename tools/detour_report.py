"""Pre-specified side prediction and masked-sense comparisons for detours."""

import argparse
import base64
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from alife.experiments import detours as d
from alife.experiments import evaluate_detours as e
from alife.experiments.archive import load


def decode(row, n):
    result = {
        k: list(base64.b64decode(row[k], validate=True))
        for k in ("arrived", "side", "away", "blocked")
    }
    if any(len(xs) != n for xs in result.values()):
        raise ValueError("Missing cases")
    for t, side, away, hit in zip(*result.values(), strict=True):
        if (
            t > e.HORIZON
            or side > 2
            or (side and not t)
            or away + hit > (t or e.HORIZON)
        ):
            raise ValueError("Invalid trajectory totals")
    return result


def metrics(key, row):
    n = e.CALIBRATE[0] if key == "calibration" else e.TEST[0]
    values = decode(row, n)
    t = values["arrived"]
    passed = [i for i, y in enumerate(t) if y > 0]
    upper = values["side"].count(1)
    lower = values["side"].count(2)
    expected = len(passed) if key != "open" else 0
    if (
        upper + lower != expected
        or (key == "neither" and passed)
        or (key == "upper" and lower)
        or (key == "lower" and upper)
    ):
        raise ValueError("Impossible barrier crossing")
    return {
        "cases": n,
        "meals": len(passed),
        "upper": upper,
        "lower": lower,
        "away": sum(values["away"][i] > 0 for i in passed),
        "arrival_sum": sum(t),
        "away_steps": sum(values["away"][i] for i in passed),
        "blocked_steps": sum(values["blocked"][i] for i in passed),
    }


def summarize(data):
    if (
        data["seeds"] != list(d.PILOT + d.SEEDS)
        or data["horizon"] != e.HORIZON
        or data["version"] != 1
    ):
        raise ValueError("Wrong circuits or horizon")
    if set(data["layouts"]) != set(e.CASES) - set(e.PROBES):
        raise ValueError("Missing or unexpected field geometry")
    if set(data["trials"]) != {
        f"{kind}-{s}" for kind in d.MIX for s in d.PILOT + d.SEEDS
    }:
        raise ValueError("Missing or unexpected controller")
    for k, raw in data["layouts"].items():
        if {name: value.tolist() for name, value in e.field(k).items()} != raw:
            raise ValueError("Mismatched geometry")
    rows = []
    all_cases = {}
    side = []
    for n in data["seeds"]:
        for kind in d.MIX:
            trial = data["trials"][f"{kind}-{n}"]
            if set(trial) != set(e.CASES):
                raise ValueError("Wrong set of tests")
            records = {key: metrics(key, trial[key]) for key in e.CASES}
            for key, values in records.items():
                rows.append({"seed": n, "training": kind, "field": key, **values})
                if n in d.SEEDS:
                    out = all_cases.setdefault(kind, {}).setdefault(key, {})
                    for field, x in values.items():
                        out[field] = out.get(field, 0) + x
            if kind == "mixed":
                pilot = records["calibration"]
                best = "upper" if pilot["upper"] >= pilot["lower"] else "lower"
                other = "upper" if best == "lower" else "lower"
                expected = records[best]["meals"]
                opposite = records[other]["meals"]
                side.append(
                    {
                        "seed": n,
                        "development": int(n in d.PILOT),
                        "upper_calibration": pilot["upper"],
                        "lower_calibration": pilot["lower"],
                        "tie": int(pilot["upper"] == pilot["lower"]),
                        "predicted": best,
                        "ordinary_on_predicted": records["pocket"][best],
                        "preferred_short": expected,
                        "other_short": opposite,
                        "difference_points": 100 * (expected - opposite) / e.TEST[0],
                    }
                )
    follow = [r for r in side if not r["development"]]
    differences = np.array([r["difference_points"] for r in follow])
    idx = np.random.default_rng(117095).integers(len(follow), size=(32768, len(follow)))
    result = {
        "follow_up_circuits": len(follow),
        "upper": sum(r["predicted"] == "upper" for r in follow),
        "ties": sum(r["tie"] for r in follow),
        "preferred_short": sum(r["preferred_short"] for r in follow),
        "other_short": sum(r["other_short"] for r in follow),
        "positive": int((differences > 0).sum()),
        "difference_points": mean(differences.tolist()),
        "interval": np.quantile(differences[idx].mean(1), [0.025, 0.975]).tolist(),
        "measurements": all_cases,
    }
    return result, rows, side


def report(root=d.ROOT):
    result, rows, side = summarize(load(root / "trials.json.gz"))
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for name, content in (("cases", rows), ("preferences", side)):
        with (root / f"{name}.csv").open("w", newline="") as out:
            writer = csv.DictWriter(
                out, fieldnames=list(content[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(content)
    keys = {k: v for k, v in result.items() if k != "measurements"}
    print(keys)
    for name, v in result["measurements"]["mixed"].items():
        k = v["meals"]
        print(
            name,
            k,
            round(100 * k / v["cases"], 3),
            "away",
            v["away"],
            "arrival",
            round(v["arrival_sum"] / k, 3) if k else "—",
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=d.ROOT)
    args = p.parse_args()
    report(args.root)
