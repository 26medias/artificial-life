"""Post-switch meal rates by trained pair, with matched uncertainty and controls."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
import torch

from alife.experiments import evaluate_return_trips as e
from alife.experiments import return_trips as tr
from alife.experiments.archive import load


def unpack(data, seeds):
    if (
        data["version"] != 1
        or data["test"] != list(e.TEST)
        or data["trips"] != e.LENGTH
        or data["switches"] != {k: list(v) for k, v in e.SWAPS.items()}
    ):
        raise ValueError("Unexpected test design")
    if data["field"] != {k: v.tolist() for k, v in tr.pair(*e.TEST).items()}:
        raise ValueError("Different starting fields")
    names = [f"{kind}-{seed}" for seed in seeds for kind in tr.HISTORY]
    n = 2 * e.TEST[0]
    if set(names) != data["times"].keys():
        raise ValueError("Wrong set of controllers")
    row = []
    for name in names:
        runs = data["times"][name]
        if runs.keys() != e.SWAPS.keys():
            raise ValueError("Wrong set of schedules")
        parts = []
        for key in e.SWAPS:
            vals = np.frombuffer(
                base64.b64decode(runs[key], validate=True), dtype=np.uint8
            )
            if len(vals) != e.LENGTH * n or vals.max() > tr.DEFAULT.steps:
                raise ValueError("Invalid arrival time or number of trips")
            parts.append(vals.reshape(e.LENGTH, n))
        row.append(parts)
    samples = np.asarray(row)
    e.check_timing(
        {
            k: torch.from_numpy(samples[:, i].transpose(1, 2, 0))
            for i, k in enumerate(e.SWAPS)
        }
    )
    return {
        name: dict(zip(e.SWAPS, values, strict=True))
        for name, values in zip(names, samples, strict=True)
    }


def measures(trips):
    def percent(key, a, b):
        return float((trips[key][a - 1 : b] > 0).mean() * 100)

    actual = trips["once"] > 0
    false = trips["false_meal"] > 0
    habit = actual[3] & ~actual[4]
    return {
        "before": percent("once", 2, 4),
        "first_change": percent("once", 5, 5),
        "recovery": percent("once", 6, 8),
        "late": percent("once", 9, 12),
        "same": percent("same", 6, 8),
        "true_sixth": percent("once", 6, 6),
        "false_sixth": percent("false_meal", 6, 6),
        "erased": percent("erase", 6, 8),
        "repeated": float((trips["three"][[3, 6, 9]] > 0).mean() * 100),
        # These exploratory counts compare paired outcomes, not just rates.
        "erasure_changes": int((actual != (trips["erase"] > 0)).sum()),
        "lower_first": int(actual[0, : actual.shape[1] // 2].sum()),
        "rescued_by_true": int((actual[5] & ~false[5]).sum()),
        "rescued_by_false": int((~actual[5] & false[5]).sum()),
        "ate_four_missed_five": int(habit.sum()),
        "then_ate_six": int(actual[5, habit].sum()),
        "then_ate_six_false": int(false[5, habit].sum()),
    }


def contrast(deltas, draws):
    values = np.asarray(deltas)
    sampled = values[draws].mean(1)
    return {
        "points": float(values.mean()),
        "positive": int((values > 0).sum()),
        "ties": int((values == 0).sum()),
        "interval": np.quantile(sampled, [0.025, 0.975]).tolist(),
    }


def summarize(data, seeds=tr.PILOTS + tr.SEEDS):
    raw = unpack(data, seeds)
    pairs, series = [], []
    for seed in seeds:
        p = {"seed": seed, "development": int(seed in tr.PILOTS)}
        for kind in tr.HISTORY:
            cases = raw[f"{kind}-{seed}"]
            p.update({kind + "_" + k: v for k, v in measures(cases).items()})
            for key, rows in cases.items():
                for i, x in enumerate(rows, 1):
                    series.append(
                        {
                            "seed": seed,
                            "training": kind,
                            "schedule": key,
                            "trip": i,
                            "changed": int(i in e.SWAPS[key]),
                            "cases": len(x),
                            "meals": int((x > 0).sum()),
                            "steps_to_meals": int(x.sum()),
                        }
                    )
        p["difference_points"] = p["changing_recovery"] - p["steady_recovery"]
        pairs.append(p)
    follow = [p for p in pairs if not p["development"]]
    if not follow:
        raise ValueError("At least one follow-up is required")
    draws = np.random.default_rng(118095).integers(
        len(follow), size=(32768, len(follow))
    )
    summary = {
        "pairs": len(follow),
        "starts": 2 * e.TEST[0],
        "primary": contrast([p["difference_points"] for p in follow], draws),
        "timelines": {},
        "means": {},
        "secondary": {},
        "individuals": [
            {
                "seed": p["seed"],
                "steady": p["steady_recovery"],
                "changing": p["changing_recovery"],
                "erased": p["changing_erased"],
                "changed": p["changing_erasure_changes"],
            }
            for p in follow
        ],
    }
    for kind in tr.HISTORY:
        valid = [raw[f"{kind}-{p['seed']}"] for p in follow]
        summary["timelines"][kind] = {
            k: (np.stack([row[k] for row in valid]) > 0).sum((0, 2)).tolist()
            for k in e.SWAPS
        }
        summary["means"][kind] = {
            k: float(np.mean([p[kind + "_" + k] for p in follow]))
            for k, v in measures(valid[0]).items()
            if isinstance(v, float)
        }
        for name, a, b in (
            ("true_minus_false", "true_sixth", "false_sixth"),
            ("true_minus_erased", "recovery", "erased"),
            ("change_minus_same", "recovery", "same"),
        ):
            summary["secondary"][kind + "_" + name] = contrast(
                [p[kind + "_" + a] - p[kind + "_" + b] for p in follow], draws
            )
    return summary, pairs, series


def report(root=tr.ROOT):
    summary, pairs, series = summarize(load(root / "trials.json.gz"))
    (root / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )
    for k, rows in (("paired", pairs), ("timelines", series)):
        with (root / (k + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(summary["primary"])
    for k, v in summary["means"].items():
        print(k, {name: round(x, 2) for name, x in v.items()})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=tr.ROOT)
    report(parser.parse_args().root)
