"""Compare actual first births across the same eight swimming networks."""

import argparse
from collections import Counter
from pathlib import Path

from tools import paired_returns as p

FIRST = 47001
ROOT = Path("results/firstborn")
SCRIPT = "tools/firstborn.cjs"
HORIZON = 120 * 12
LIMIT = 33 * 12
CONDITIONS = ("empty", "warning")
STATUS = ("birth", "timeout", "death", "no warning")
BODY = {"parent": 1, "baby": 2, "both": 3}
RECIPIENTS = ("none", "parent", "baby")


def valid_chase(event):
    if set(event) != {"survivors", "bite", "start", "elapsed"}:
        return False
    alive, bite, start, elapsed = (
        event[k] for k in ("survivors", "bite", "start", "elapsed")
    )
    if (
        type(alive) is not int
        or alive not in range(4)
        or type(bite) is not int
        or bite not in range(3)
        or type(elapsed) is not int
        or not 1 <= elapsed <= LIMIT
    ):
        return False
    if start is None:
        return not alive and not bite
    if type(start) is not int or not 0 <= start <= min(29 * 12, elapsed):
        return False
    # When an attack is active at birth, the time already spent aiming
    # and charging is not included in the stored interval.
    if start == 0:
        return elapsed < 39
    return 0 <= elapsed - start <= 38 and (elapsed - start >= 12 or not alive)


def qualified(batch, network):
    rows = batch["rows"]
    if (
        batch["policy"] != network
        or batch["first"] != FIRST
        or batch["count"] != 256
        or [t["seed"] for t in rows] != list(range(FIRST, FIRST + 256))
    ):
        raise ValueError("Expected one row per pond for the specified network")
    births = []
    for row in rows:
        status = row["status"]
        tick = row["tick"]
        if (
            status not in STATUS
            or type(tick) is not int
            or not 1 <= tick <= HORIZON
            or (status == "timeout" and tick != HORIZON)
            or (status in ("birth", "no warning") and tick < 36 * 12)
        ):
            raise ValueError("Invalid founder outcome or age")
        keys = {"tick", "seed", "status"}
        if status == "birth":
            keys.update(CONDITIONS)
        if set(row) != keys:
            raise ValueError("Expected two outcomes for a qualifying birth only")
        if status == "birth":
            if not all(valid_chase(row[k]) for k in CONDITIONS):
                raise ValueError("Invalid birth comparison")
            starts = {row[k]["start"] for k in CONDITIONS} - {None}
            if len(starts) > 1:
                raise ValueError("The automatic attack must start at the same time")
            births.append(row)
    return births


def outcomes(rows):
    """Child and parent counted in the same pair, including deaths before a bite."""
    result = {"n": len(rows)}
    for who, bits in BODY.items():
        states = Counter(
            tuple(
                (row[k]["survivors"] & bits) == bits and not (row[k]["bite"] & bits)
                for k in CONDITIONS
            )
            for row in rows
        )
        a = states[True, False] + states[True, True]
        b = states[False, True] + states[True, True]
        result.update(
            {
                "empty_" + who: a,
                "warning_" + who: b,
                "helped_" + who: states[False, True],
                "hurt_" + who: states[True, False],
                "points_" + who: 100 * (b - a) / len(rows) if rows else None,
            }
        )
    counts = Counter((t["empty"]["bite"], t["warning"]["bite"]) for t in rows)
    for i, old in enumerate(RECIPIENTS):
        for j, new in enumerate(RECIPIENTS):
            result[old + "_to_" + new] = counts[i, j]
    for k in CONDITIONS:
        result["deaths_" + k] = sum(2 - t[k]["survivors"].bit_count() for t in rows)
        result["no_attack_" + k] = sum(t[k]["start"] is None for t in rows)
    return result


def summarize(batches):
    networks = []
    cases = []
    by_timing = []
    for label, network, batch in zip(
        ("Pip", *"ABCDEFG"), p.SEEDS, batches, strict=True
    ):
        eligible = qualified(batch, network)
        status = Counter(x["status"] for x in batch["rows"])
        base = {"name": label, "network": network}
        networks.append(
            base
            | {
                "died": status["death"],
                "timeout": status["timeout"],
                "without_record": status["no warning"],
            }
            | outcomes(eligible)
        )
        for timing in (True, False):
            by_timing.append(
                base
                | {"already_attacking": timing}
                | outcomes(
                    [x for x in eligible if (x["empty"]["start"] == 0) == timing]
                )
            )
        if label != "Pip":
            cases.extend(eligible)
    stats = {
        "first": FIRST,
        "count": 256,
        "development": networks[0],
        "others": [x["network"] for x in networks[1:] if x["n"]],
        "died": sum(t["died"] for t in networks[1:]),
        "timeout": sum(t["timeout"] for t in networks[1:]),
        "without_record": sum(t["without_record"] for t in networks[1:]),
        "primary": p.estimate(
            [t["points_baby"] for t in networks[1:] if t["n"]], 366011
        ),
        "families": outcomes(cases),
        "during": outcomes([t for t in cases if t["empty"]["start"] == 0]),
        "between": outcomes([t for t in cases if t["empty"]["start"] != 0]),
    }
    return networks, by_timing, stats


def main():
    args = p.options(argparse.ArgumentParser(description=__doc__), ROOT)
    trials = p.inputs(args, args.root, SCRIPT, FIRST)
    networks, timing, stats = summarize(trials)
    p.store(args.root / "trials.json.gz", trials, args.check)
    p.store(args.root / "summary.json", stats, args.check)
    p.table(args.root / "families.csv", networks, args.check)
    p.table(args.root / "timing.csv", timing, args.check)
    print(
        len(trials) * 256,
        "ponds.",
        stats["families"]["n"],
        "eligible families in the seven other networks.",
    )
    print(stats["primary"])


if __name__ == "__main__":
    main()
