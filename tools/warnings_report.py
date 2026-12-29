"""Rebuild the summary of newborn contacts in the original colony.

Each input file is an independent range from examples/colony-family.cjs.
Published CSV files include each seed and an empty child field for exclusions.
"""

import argparse
import csv
import json
from pathlib import Path

OUT = Path("results/warnings")
SWITCHES = ("stable", "switched")
MEASURES = ("firstBite", "bites", "feeding", "alive")
CONTROL = ("empty", "copy", "opposite")


def columns(names):
    return ["seed", "child", "parent", "policy"] + [
        f"{which}_{name}_{metric}"
        for which in SWITCHES
        for name in names
        for metric in MEASURES
    ]


def ingest(sources, target, *, names):
    """Preserve all outcomes without rounding. An absent first bite is blank."""
    rows = []
    for path in sources:
        trial = json.loads(path.read_text())
        if trial["birth"] != 240 or trial["span"] != 100:
            raise ValueError("Unexpected time window")
        if list(range(trial["first"], trial["first"] + trial["count"])) != [
            row["seed"] for row in trial["rows"]
        ]:
            raise ValueError("Missing or shuffled seeds")
        rows.extend(trial["rows"])
    with target.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns(names))
        for row in sorted(rows, key=lambda r: r["seed"]):
            if row["child"] is None:
                writer.writerow([row["seed"]] + [""] * (len(columns(names)) - 1))
                continue
            writer.writerow(
                [row[key] for key in ("seed", "child", "parent", "policy")]
                + [
                    value if type(value) is not bool else int(value)
                    for which in SWITCHES
                    for name in names
                    for value in (row[which][name][metric] for metric in MEASURES)
                ]
            )


def load(path, *, first, count, names):
    with path.open() as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != columns(names):
            raise ValueError("Unexpected colony columns")
        raw = list(reader)
    if list(range(first, first + count)) != [int(row["seed"]) for row in raw]:
        raise ValueError("Expected the complete range of colony seeds")
    rows = []
    for row in raw:
        if None in row or None in row.values():
            raise ValueError("Incomplete or extra columns in a colony row")
        if not row["child"]:
            if any(value for key, value in row.items() if key != "seed"):
                raise ValueError("Excluded colony has outcomes")
            continue
        if (
            not row["policy"]
            or not row["parent"]
            or not 0 < int(row["parent"]) < int(row["child"])
        ):
            raise ValueError("Family is missing its policy or parent")
        for which in SWITCHES:
            for name in names:
                prefix = f"{which}_{name}_"
                recorded = row[prefix + "firstBite"]
                first_bite = int(recorded) if recorded else None
                bites, feeding, alive = (int(row[prefix + m]) for m in MEASURES[1:])
                if not (
                    (first_bite is None or 1 <= first_bite <= 100)
                    and 0 <= bites <= 4
                    and 0 <= feeding <= 100
                    and alive in (0, 1)
                    and bool(first_bite) == bool(bites)
                ):
                    raise ValueError("Impossible newborn outcome")
                row[prefix + "injury"] = int(bites > 0)
        rows.append(row)
    if not rows:
        raise ValueError("No eligible newborns")
    return rows


def benefit(row, which, compared="copy", baseline="empty"):
    return row[f"{which}_{baseline}_injury"] - row[f"{which}_{compared}_injury"]


def pairs(rows, names):
    totals = {}
    for which in SWITCHES:
        counts = {}
        for name in names:
            fields = ("injury", "bites", "feeding", "alive")
            counts[name] = {
                f: sum(int(r[f"{which}_{name}_{f}"]) for r in rows) for f in fields
            }
            if name == "empty":
                continue
            d = [benefit(r, which, name) for r in rows]
            both = counts["empty"]["injury"] - d.count(1)
            counts[name].update(
                helped=d.count(1),
                hurt=d.count(-1),
                both=both,
                neither=d.count(0) - both,
            )
        totals[which] = counts
    return dict(families=len(rows), **totals)


def contrasts(rows):
    """Resample whole worlds. Within-world differences stay paired."""
    import numpy as np

    names = (
        "interaction",
        "stable",
        "switched",
        "oppositeStable",
        "oppositeSwitched",
        "copyVsOppositeStable",
        "copyVsOppositeSwitched",
    )
    values = []
    for row in rows:
        s, t = (benefit(row, w) for w in SWITCHES)
        a, b = (benefit(row, w, "opposite") for w in SWITCHES)
        values.append((s - t, s, t, a, b, s - a, t - b))
    matrix = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(112095)
    blocks = []
    for _ in range(128):
        index = rng.integers(len(matrix), size=(256, len(matrix)))
        # Weight by multiplicity to bound memory without changing the draw.
        weights = np.asarray([np.bincount(i, minlength=len(matrix)) for i in index])
        blocks.append(weights @ matrix / len(matrix))
    lower, upper = np.quantile(np.vstack(blocks), [0.025, 0.975], axis=0)
    return {
        key: {
            "points": round(float(m) * 100, 5),
            "interval": [round(float(lo) * 100, 5), round(float(hi) * 100, 5)],
        }
        for key, m, lo, hi in zip(names, matrix.mean(0), lower, upper, strict=True)
    }


def summarize(folder=OUT):
    pilot = load(folder / "pilot.csv", first=20001, count=512, names=CONTROL[:2])
    rows = load(folder / "replication.csv", first=30001, count=2048, names=CONTROL)
    return {
        "pilot": pairs(pilot, CONTROL[:2]),
        "replication": pairs(rows, CONTROL),
        "byPolicy": {
            key: pairs([r for r in rows if r["policy"] == key], CONTROL)
            for key in sorted({r["policy"] for r in rows})
        },
        "pebblePattern": sum(
            benefit(r, "stable") == 1 and benefit(r, "switched") == -1 for r in rows
        ),
        "benefit": contrasts(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--replication", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        ingest([args.pilot], args.out / "pilot.csv", names=CONTROL[:2])
    if args.replication:
        ingest(args.replication, args.out / "replication.csv", names=CONTROL)
    summary = summarize(args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "byPolicy"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
