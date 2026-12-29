"""Count contacts and changes in distance for matched returns after a meal or sting."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from tools.timing_report import NETS

OUT = Path("results/firefly")
WORLDS = range(51001, 51257)
ENERGIES = (22, 35, 50, 65, 85)
MODES = ("same", "new", "hidden")
HISTORIES = ("food", "sting")
KEYS = tuple(
    f"{history}_{mode}_{energy}"
    for history in HISTORIES
    for mode in MODES
    for energy in ENERGIES
)


def read(path, network):
    data = json.loads(path.read_text())
    if data["policy"] != network or [r["seed"] for r in data["rows"]] != list(WORLDS):
        raise ValueError("Expected one return per pond and network in order")
    for row in data["rows"]:
        if set(row["results"]) != set(KEYS):
            raise ValueError("Missing control or energy level")
        for step, distance in row["results"].values():
            # 2.2 - .132 - .2 gap. The fastest possible stroke is <.106.
            if type(step) is not int or (step != 0 and not 18 <= step <= 48):
                raise ValueError("Invalid contact time")
            if type(distance) not in (float, int) or not -1.27 <= distance <= 1.27:
                raise ValueError("Impossible movement in the first second")
    return [r["results"] for r in data["rows"]]


def contrast(rows):
    a, b = "sting_same_22", "sting_same_65"
    pairs = [(r[a][0] > 0, r[b][0] > 0) for r in rows]
    counts = {
        name: pairs.count(key)
        for name, key in zip(
            ("lowOnly", "highOnly", "both", "neither"),
            ((True, False), (False, True), (True, True), (False, False)),
            strict=True,
        )
    }
    return {
        **counts,
        "points": 100 * (counts["lowOnly"] - counts["highOnly"]) / len(rows),
    }


def timing(rows, mode):
    """Exploratory, using only pairs in which both bodies hit the light."""
    pairs = [(r[f"food_{mode}_22"], r[f"sting_{mode}_22"]) for r in rows]
    both = [(a, b) for a, b in pairs if a[0] and b[0]]
    delay = [b[0] - a[0] for a, b in both]
    return {
        "both": len(both),
        "earlierAfterFood": sum(x > 0 for x in delay),
        "earlierAfterSting": sum(x < 0 for x in delay),
        "sameStep": delay.count(0),
        "fartherAfterOneSecondAfterSting": sum(b[1] < 0 for _, b in both),
        "medianDelaySteps": float(median(delay)) if delay else None,
    }


def summarize(source):
    import numpy as np

    groups = {n: read(source / f"{n}.json", n) for n in NETS}
    by_network = {}
    for n, rows in groups.items():
        by_network[n] = {
            "contrast": contrast(rows),
            "timing": {k: timing(rows, k) for k in MODES},
            "contacts": {key: sum(r[key][0] > 0 for r in rows) for key in KEYS},
            "progress": {key: mean(r[key][1] for r in rows) for key in KEYS},
        }

    def average(field, key):
        return mean(by_network[n][field][key] for n in NETS[1:])

    points = np.array([by_network[n]["contrast"]["points"] for n in NETS[1:]])
    samples = (
        np.random.default_rng(114095).choice(points, (32768, len(points))).mean(axis=1)
    )
    return {
        "timing": {
            k: timing([r for n in NETS[1:] for r in groups[n]], k) for k in MODES
        },
        "networkCount": len(points),
        "ponds": len(WORLDS),
        "conditions": len(KEYS),
        "primary": float(points.mean()),
        "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        "contacts": {k: 100 * average("contacts", k) / len(WORLDS) for k in KEYS},
        "progress": {k: average("progress", k) for k in KEYS},
        "networks": by_network,
    }


def generate(target=OUT):
    result = summarize(target / "returns")
    (target / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (target / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "network",
                "development",
                "history",
                "light",
                "energy_percent",
                "contacts",
                "worlds",
                "mean_distance_reduced_at_one_second",
            )
        )
        for n, row in result["networks"].items():
            for k in KEYS:
                writer.writerow(
                    (
                        n,
                        int(n == NETS[0]),
                        *k.split("_"),
                        row["contacts"][k],
                        len(WORLDS),
                        row["progress"][k],
                    )
                )
    print("Previous sting, 22% minus 65% energy", result["primary"], result["interval"])
    for n, v in result["networks"].items():
        print(n, v["contrast"])
    for mode in MODES:
        for history in HISTORIES:
            for field in ("contacts", "progress"):
                print(
                    mode,
                    history,
                    field,
                    [
                        round(result[field][f"{history}_{mode}_{e}"], 3)
                        for e in ENERGIES
                    ],
                )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    generate(p.parse_args().out)
