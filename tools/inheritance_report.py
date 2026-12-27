"""Summarize within-world transplant contrasts, keeping extinction visible."""

import argparse
import json
from pathlib import Path
from statistics import mean


def paired(a, b, key):
    """Compare only the worlds represented in both arms of one training seed."""

    def index(run):
        return dict(zip(run["surviving_worlds"], run["paired"][key], strict=True))

    x, y = index(a), index(b)
    return [x[i] - y[i] for i in sorted(x.keys() & y.keys())]


def summarize(data):
    results = {}
    for motor in sorted({row["motor"] for row in data["runs"]}):
        groups = {}
        for row in data["runs"]:
            if row["motor"] == motor:
                groups.setdefault(row["seed"], {})[row["inherit"]] = row
        summary = {}
        for inherit in [True, False]:
            runs = [group[inherit] for group in groups.values()]
            values = {}
            for key in runs[0]["means"]:
                x = [r["means"][key] for r in runs if r["means"][key] is not None]
                values[key] = mean(x) if x else None
            summary["inherit" if inherit else "redraw"] = {
                "worlds": data["worlds"] * len(runs),
                "surviving": sum(len(r["surviving_worlds"]) for r in runs),
                **values,
            }
        for key in ["home_difference", "specificity", "excess_reduction"]:
            deltas = [paired(v[True], v[False], key) for v in groups.values()]
            estimates = [mean(x) for x in deltas if x]
            summary["paired_" + key] = {
                "worlds": sum(len(x) for x in deltas),
                "by_seed": [mean(x) if x else None for x in deltas],
                "mean": mean(estimates) if estimates else None,
            }
        results[motor] = summary
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=Path("results/inheritance"))
    args = p.parse_args()
    print(
        json.dumps(
            {
                path.stem: summarize(json.loads(path.read_text()))
                for path in sorted(args.path.glob("*.json"))
            },
            indent=2,
        )
    )
