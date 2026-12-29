"""Aggregate paired escapes when the same bite record is unreadable at different times."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

OUT = Path("results/timing")
NETS = (197011, 197017, 197029, 197037, 197049, 197061, 197071, 197079)
MODES = ("full", "never", "first", "aim", "rush", "gap")
WORLDS = range(41001, 41257)
COLUMNS = (
    "network",
    "world",
    "eligible",
    *(x for mode in MODES for x in (mode, mode + "_step")),
    "read_x",
    "read_y",
    "hidden_x",
    "hidden_y",
)


def ingest(files, target):
    """Convert Node's signed step to explicit outcome and time columns."""
    records = []
    for file in files:
        data = json.loads(file.read_text())
        if data["first"] != WORLDS.start or data["count"] != len(WORLDS):
            raise ValueError("Unexpected batch")
        for row in data["rows"]:
            line = [data["policy"], row["seed"], int(row["eligible"])]
            if row["eligible"]:
                for mode in MODES:
                    n = row["outcomes"][mode]
                    line.extend(("escape" if n > 0 else "bite", abs(n)))
                line.extend(row["aim"] + row["noMemoryAim"])
            else:
                line.extend([""] * (len(COLUMNS) - len(line)))
            records.append(line)
    with target.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(sorted(records))


def load(file):
    with file.open(newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("Check column names")
        all_rows = list(reader)
    if [(int(r["network"]), int(r["world"])) for r in all_rows] != [
        (network, world) for network in NETS for world in WORLDS
    ]:
        raise ValueError("Missing, repeated or shuffled trials")
    groups = {k: [] for k in NETS}
    for row in all_rows:
        if None in row or None in row.values():
            raise ValueError("Incomplete row")
        if row["eligible"] == "0":
            if any(row[c] for c in COLUMNS[3:]):
                raise ValueError("Unexpected results for an excluded world")
            continue
        if row["eligible"] != "1":
            raise ValueError("Missing eligibility")
        for mode in MODES:
            step = int(row[mode + "_step"])
            # A charge can end early if the biter reaches a bank.
            if not (row[mode] in ("escape", "bite") and 13 <= step <= 39):
                raise ValueError("Impossible outcome or decision number")
        vectors = [
            complex(float(row[p + "_x"]), float(row[p + "_y"]))
            for p in ("read", "hidden")
        ]
        if not all(abs(v) <= 1.000001 for v in vectors):
            raise ValueError("Invalid movement vector")
        a, b = vectors
        row["strength"] = abs(a) - abs(b)
        if min(abs(a), abs(b)) > 0.025:
            cosine = (a * b.conjugate()).real / (abs(a) * abs(b))
            row["angle"] = math.degrees(math.acos(min(1, max(-1, cosine))))
        groups[int(row["network"])].append(row)
    return groups


def change(rows, a, b):
    first = sum(r[a] == "escape" and r[b] == "bite" for r in rows)
    second = sum(r[b] == "escape" and r[a] == "bite" for r in rows)
    both = sum(r[a] == r[b] == "escape" for r in rows)
    return {
        "firstOnly": first,
        "secondOnly": second,
        "both": both,
        "neither": len(rows) - first - second - both,
        "points": 100 * (first - second) / len(rows) if rows else None,
    }


def counts(rows):
    angles = [r["angle"] for r in rows if "angle" in r]
    return {
        "eligible": len(rows),
        "excluded": len(WORLDS) - len(rows),
        "escapes": {k: sum(r[k] == "escape" for r in rows) for k in MODES},
        "rushVsGap": change(rows, "rush", "gap"),
        "fullVsNever": change(rows, "full", "never"),
        "fullVsAim": change(rows, "full", "aim"),
        "angles": len(angles),
        "medianDegrees": median(angles) if angles else None,
        "medianStrengthChange": median(r["strength"] for r in rows) if rows else None,
    }


def summarize(path):
    import numpy as np

    groups = load(path)
    per = {k: counts(v) for k, v in groups.items()}
    eligible = [k for k in NETS[1:] if groups[k]]
    if not eligible:
        raise ValueError("No non-development network qualified")
    points = np.array([per[k]["rushVsGap"]["points"] for k in eligible])
    samples = (
        np.random.default_rng(113095)
        .choice(points, (32768, len(eligible)))
        .mean(axis=1)
    )
    return {
        "networks": per,
        "trainingRuns": len(eligible),
        "meanEscapePercent": {
            mode: mean(100 * per[k]["escapes"][mode] / len(groups[k]) for k in eligible)
            for mode in MODES
        },
        "meanPoints": float(points.mean()),
        "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "encounters.csv"
    if args.sources:
        ingest(args.sources, path)
    summary = summarize(path)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.out.resolve() == OUT.resolve():
        (Path("docs") / "timing.json").write_bytes((OUT / "summary.json").read_bytes())
    print(json.dumps({k: v for k, v in summary.items() if k != "networks"}))


if __name__ == "__main__":
    main()
