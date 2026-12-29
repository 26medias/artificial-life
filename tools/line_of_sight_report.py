"""Measure the effect of removing a biter in matched visual surroundings."""

import argparse
from pathlib import Path

import numpy as np

from tools import paired_returns as p

FIRST = 45001
ROOT = Path("results/line-of-sight")
SCRIPT = "tools/line_of_sight.cjs"
OFFSETS = ("alone", "blocked", "-4", "4", "-12", "12")


def summarize(network, batch):
    data = batch["rows"]
    if (
        batch["policy"] != network
        or batch["first"] != FIRST
        or batch["count"] != 256
        or [r["seed"] for r in data] != list(range(FIRST, FIRST + 256))
        or any(set(r) != {"seed", "biter", "neighbor", *OFFSETS} for r in data)
    ):
        raise ValueError("Expected every pond, starting arrangement and angle")
    for row in data:
        b, n = row["biter"], row["neighbor"]
        if (
            not b
            or not set(b) <= set(n) <= set(range(64))
            or any(set(b) & {(x + int(k)) % 64 for x in n} for k in OFFSETS[2:])
        ):
            raise ValueError("Invalid overlap or gaps in the shadow")
    # Axes are radial and tangential to the attacker. The first component
    # is positive for requests that point away from it.
    samples = np.asarray([[r[k] for k in OFFSETS] for r in data], dtype=float)
    if samples.shape != (256, 6, 5) or not np.isfinite(samples).all():
        raise ValueError("Expected complete and finite directions and weights")
    push = samples[:, :, :2]
    absent = samples[:, :, 2:4]
    attention = samples[:, :, 4]
    change = np.linalg.norm(push - absent, axis=-1)
    if (
        np.any(np.linalg.norm(push, axis=-1) > 1.000001)
        or np.any(np.linalg.norm(absent, axis=-1) > 1.000001)
        or np.any((attention < 0) | (attention > 1.000001))
        or np.any(change[:, 1] != 0)
        or np.any(attention[:, 1] != 0)
        or not np.allclose(attention[:, 0], 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("Invalid command or failed control")
    away = push[:, :, 0]
    values = {"network": network}
    for name, ids in [
        ("alone", [0]),
        ("blocked", [1]),
        ("near", [2, 3]),
        ("wide", [4, 5]),
    ]:
        for key, m in [
            ("change", change),
            ("away", away),
            ("without_away", absent[:, :, 0]),
            ("weight", attention),
        ]:
            values[f"{name}_{key}"] = float(m[:, ids].mean())
    near, wide = away[:, 2:4], away[:, 4:6]
    values.update(
        difference=values["wide_change"] - values["near_change"],
        toward_to_away=int(((near < 0) & (wide > 0)).sum()),
        away_to_toward=int(((near > 0) & (wide < 0)).sum()),
        paired_sides=int(near.size),
        side_negative=float((change[:, 4] - change[:, 2]).mean()),
        side_positive=float((change[:, 5] - change[:, 3]).mean()),
    )
    return values


def analyze(records):
    rows = [summarize(k, r) for k, r in zip(p.SEEDS, records, strict=True)]
    follow = rows[1:]
    counts = ("toward_to_away", "away_to_toward", "paired_sides")
    return rows, {
        "development": rows[0],
        "networks": [r["network"] for r in follow],
        "primary": p.estimate([r["difference"] for r in follow], 364021),
        "averages": {
            k: float(np.mean([r[k] for r in follow]))
            for k in rows[0]
            if k not in (*counts, "network")
        },
        "counts": {k: sum(r[k] for r in follow) for k in counts},
    }


def main():
    args = p.options(argparse.ArgumentParser(description=__doc__), ROOT)
    records = p.inputs(args, args.root, SCRIPT, FIRST)
    rows, stats = analyze(records)
    p.store(args.root / "trials.json.gz", records, args.check)
    p.table(args.root / "networks.csv", rows, args.check)
    p.store(args.root / "summary.json", stats, args.check)
    print(stats["primary"])
    print(stats["counts"])


if __name__ == "__main__":
    main()
