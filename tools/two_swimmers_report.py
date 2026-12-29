"""Count who gets caught when a second swimmer starts with a copied warning."""

import argparse
from collections import Counter
from pathlib import Path

from tools import paired_returns as p

FIRST = 46001
ROOT = Path("results/two-swimmers")
SCRIPT = "tools/two_swimmers.cjs"
OFFSETS = ("0", "4", "-4", "12", "-12")
MODES = {"visible": ("empty", "warning"), "hidden": ("hidden", "hiddenWarning")}
OUTCOMES = ("first", "second", "safe")


def validate(network, batch):
    rows = batch["rows"]
    if (
        batch["policy"] != network
        or batch["first"] != FIRST
        or batch["count"] != 256
        or [r["seed"] for r in rows] != list(range(FIRST, FIRST + 256))
        or any(set(r) != {"seed", "alone", *OFFSETS} for r in rows)
    ):
        raise ValueError("Expected each pond and angle exactly once")

    def valid(pair, alone=False):
        return (
            isinstance(pair, list)
            and len(pair) == 2
            and pair[0] in OUTCOMES
            and (not alone or pair[0] != "second")
            and type(pair[1]) is int
            and 13 <= pair[1] <= 39
        )

    keys = {key for pair in MODES.values() for key in pair}
    for r in rows:
        if not valid(r["alone"], alone=True) or any(
            set(r[k]) != keys or any(not valid(t) for t in r[k].values())
            for k in OFFSETS
        ):
            raise ValueError("Expected four paired outcomes and one lone control")


def effects(rows, offsets, visibility):
    before, after = MODES[visibility]
    pairs = Counter((r[k][before][0], r[k][after][0]) for r in rows for k in offsets)
    total = pairs.total()
    if not total:
        raise ValueError("Missing pair")
    results = {"pairs": total}
    for outcome in OUTCOMES:
        a = sum(pairs[outcome, b] for b in OUTCOMES)
        b = sum(pairs[t, outcome] for t in OUTCOMES)
        results[f"empty_{outcome}"] = a
        results[f"warned_{outcome}"] = b
        # Positive means fewer bites to that animal or more shared escapes.
        results[f"benefit_{outcome}_points"] = (
            100 * (b - a if outcome == "safe" else a - b) / total
        )
    for a in OUTCOMES:
        for b in OUTCOMES:
            results[f"{a}_to_{b}"] = pairs[a, b]
    return results


def analyze(records):
    networks, positions = [], []
    for seed, batch in zip(p.SEEDS, records, strict=True):
        validate(seed, batch)
        rows = batch["rows"]
        for mode in MODES:
            base = {"network": seed, "visibility": mode}
            networks.append(
                base
                | {
                    "alone_bitten": sum(t["alone"][0] == "first" for t in rows),
                    "alone_n": len(rows),
                }
                | effects(rows, OFFSETS, mode)
            )
            for k in OFFSETS:
                positions.append(
                    base | {"degrees": int(k) * 5.625} | effects(rows, [k], mode)
                )

    others = [t for batch in records[1:] for t in batch["rows"]]
    stats = {
        "chases": len(records) * 256 * (1 + 4 * len(OFFSETS)),
        "development": networks[:2],
        "networks": list(p.SEEDS[1:]),
        "alone": {
            "first": sum(r["alone"][0] == "first" for r in others),
            "total": len(others),
        },
        "primary": p.estimate(
            [
                r["benefit_second_points"]
                for r in networks[2:]
                if r["visibility"] == "visible"
            ],
            365021,
        ),
    }
    for mode in MODES:
        stats[mode] = effects(others, OFFSETS, mode)
        stats[mode]["degrees"] = {
            str(int(k) * 5.625): effects(others, [k], mode) for k in OFFSETS
        }
    return networks, positions, stats


def browser(records):
    """One character per contrast. Before and after are two base-three digits."""
    data = {}
    for label, batch in zip(("Pip", *"ABCDEFG"), records, strict=True):
        item = {"network": batch["policy"]}
        data[label] = item
        for mode, (a, b) in MODES.items():
            item[mode] = {
                k: "".join(
                    str(3 * OUTCOMES.index(r[k][a][0]) + OUTCOMES.index(r[k][b][0]))
                    for r in batch["rows"]
                )
                for k in OFFSETS
            }
    return {"first": FIRST, "outcomes": list(OUTCOMES), "brains": data}


def main():
    args = p.options(argparse.ArgumentParser(description=__doc__), ROOT)
    records = p.inputs(args, args.root, SCRIPT, FIRST)
    networks, positions, stats = analyze(records)
    p.store(args.root / "trials.json.gz", records, args.check)
    p.table(args.root / "networks.csv", networks, args.check)
    p.table(args.root / "placements.csv", positions, args.check)
    p.store(args.root / "summary.json", stats, args.check)
    p.store(args.web / "two-swimmers.json", browser(records), args.check)
    print(stats["chases"], "chases")
    print(stats["primary"])
    for mode in MODES:
        print(mode, {k: v for k, v in stats[mode].items() if k != "degrees"})


if __name__ == "__main__":
    main()
