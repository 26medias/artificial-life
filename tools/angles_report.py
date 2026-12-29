"""Count real descendants, independently verify each pedigree, summarize fresh shores."""

import argparse
import base64
import csv
import json
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path
from statistics import mean

from alife.core import RandomStream
from alife.experiments import angles as a
from alife.experiments.archive import load, save

OUT = Path("results/angles")


def unpack(text, n, high):
    values = base64.b64decode(text, validate=True)
    if len(values) != n or max(values) > high:
        raise ValueError("Malformed or impossible history")
    return values


def details(row, n, cfg=a.DEFAULT):
    lifetime = unpack(row["steps"], n, cfg.steps)
    survivors = unpack(row["survivors"], n, 1)
    commands = unpack(row["commands"], n * cfg.steps, 2)
    if min(lifetime) < 1 or any(
        alive and t != cfg.steps for t, alive in zip(lifetime, survivors, strict=True)
    ):
        raise ValueError("Unexpected lifetime")
    if any(
        any(commands[i + t * n :: n]) for i, t in enumerate(lifetime) if t < cfg.steps
    ):
        raise ValueError("Movement after death")
    eligible = sum(
        max(0, n_meal - 2)
        for i in range(n)
        if (n_meal := cfg.steps - commands[i::n].count(0)) > 2
    )
    if row["eligible"] != eligible or not 0 <= row["returns"] <= eligible:
        raise ValueError("Missing or excess meal returns")
    deaths = row["deaths"]
    if len(deaths) != 3 or min(deaths) < 0 or sum(deaths) + sum(survivors) != n:
        raise ValueError("Unaccounted deaths")
    return lifetime, {
        "decisions": mean(lifetime),
        "alive": sum(survivors) / n,
        "starved": deaths[0] / n,
        "injured": deaths[1] / n,
        "both": deaths[2] / n,
        "eligible": eligible,
        "returns": row["returns"],
        "fraction": row["returns"] / eligible if eligible else None,
    }


def birth_draws(cfg):
    draws = []
    for t in range(cfg.transitions):
        stream = RandomStream(cfg.birth, "cpu", "birth", str(t))

        def numbers(rng):
            return rng.uniform(cfg.populations, cfg.size).flatten().tolist()

        genes = stream.fork("genes")
        parent = numbers(stream.fork("parent"))
        change = numbers(genes.fork("change"))
        offsets = numbers(genes.fork("other"))
        deltas = [
            1 + int(3 * x) if mutate < cfg.mutation else 0
            for mutate, x in zip(change, offsets, strict=True)
        ]
        draws.append((parent, deltas))
    return draws


def inspect(record, draws, cfg=a.DEFAULT, *, neutral=False):
    n = cfg.populations * cfg.size
    history = record["generations"]
    if len(history) != cfg.transitions:
        raise ValueError("Missing transitions")
    expected = bytes(a.founders(cfg).flatten().tolist())
    time = []
    for t in range(cfg.transitions + 1):
        current = unpack(
            record["final"] if t == cfg.transitions else history[t]["angle"], n, 3
        )
        if current != expected:
            raise ValueError("Inherited angle or initial genotype is wrong")
        time.append([current.count(j) / n for j in range(4)])
        if t == cfg.transitions:
            break
        item = history[t]
        lifetime = bytes([1]) * n if neutral else details(item["lives"], n, cfg)[0]
        parents = unpack(item["parent"], n, cfg.size - 1)
        u, delta = draws[t]
        children = bytearray()
        for start in range(0, n, cfg.size):
            sums = list(accumulate(lifetime[start : start + cfg.size]))
            boundaries = [x / sums[-1] for x in sums]
            for child in range(start, start + cfg.size):
                parent = bisect_right(boundaries, u[child])
                if parents[child] != parent:
                    raise ValueError("An archived parent missed the lifetime draw")
                children.append((current[start + parent] + delta[child]) % 4)
        expected = bytes(children)
    final = [
        [current[s : s + cfg.size].count(i) for i in range(4)]
        for s in range(0, n, cfg.size)
    ]
    return time, final


def audit(root=OUT, cfg=a.DEFAULT):
    draws = birth_draws(cfg)
    neutral = a.neutral(cfg)
    time, counts = inspect(neutral, draws, cfg, neutral=True)
    history = {0: {"neutral": time}}
    final = {0: {"neutral": counts}}
    fresh = {}
    for n in a.r.SEEDS:
        raw = load(root / "generations" / f"{n}.json.gz")
        if any(raw[key] != v for key, v in a.metadata(n, cfg).items()) or set(
            raw["populations"]
        ) != set(a.TREATMENTS):
            raise ValueError("Wrong source, treatment or settings")
        history[n], final[n], fresh[n] = {}, {}, {}
        for kind, target in raw["populations"].items():
            history[n][kind], final[n][kind] = inspect(target, draws, cfg)
            if len(target["fresh"]) != 4:
                raise ValueError("Test all four angles")
            fresh[n][kind] = [
                details(row, cfg.fresh, cfg)[1] for row in target["fresh"]
            ]
    return neutral, history, final, fresh


def summarize(history, fresh, cfg=a.DEFAULT):
    import numpy as np

    idx = np.random.default_rng(116095).integers(
        len(a.FOLLOW), size=(32768, len(a.FOLLOW))
    )
    means = {
        k: np.mean([history[n][k] for n in a.FOLLOW], axis=0).tolist()
        for k in a.TREATMENTS
    }
    means["neutral"] = history[0]["neutral"]
    contrasts = {}
    for x, y in [
        ("quarter", "eighth"),
        ("quarter", "neutral"),
        ("eighth", "neutral"),
        ("eighth", "drift"),
        ("eighth", "rooted"),
        ("eighth", "hidden"),
    ]:
        values = np.array(
            [
                100
                * (history[n][x][-1][3] - history[0 if y == "neutral" else n][y][-1][3])
                for n in a.FOLLOW
            ]
        )
        boot = values[idx].mean(axis=1)
        contrasts[x + "-" + y] = {
            "values": values.tolist(),
            "mean": float(values.mean()),
            "interval": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    test = {}
    for k in a.TREATMENTS:
        test[k] = []
        for j in range(4):
            rows = [fresh[n][k][j] for n in a.FOLLOW]
            means_j = {
                field: mean(r[field] for r in rows)
                for field in ("decisions", "alive", "starved", "injured", "both")
            }
            for field in ("eligible", "returns"):
                means_j[field] = sum(r[field] for r in rows)
            denom = means_j["eligible"]
            means_j["fraction"] = means_j["returns"] / denom if denom else None
            test[k].append(means_j)
    return {
        "networks": list(a.FOLLOW),
        "angles": list(a.ANGLES),
        "generations": cfg.transitions,
        "frequencies": means,
        "contrasts": contrasts,
        "fresh": test,
    }


def report(root=OUT):
    neutral, history, final, fresh = audit(root)
    save(root / "neutral.json.gz", neutral)
    summary = summarize(history, fresh)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for filename, title, data in [
        ("populations", "population", final),
        ("history", "generation", history),
    ]:
        with (root / f"{filename}.csv").open("w", newline="") as file:
            table = csv.writer(file, lineterminator="\n")
            table.writerow(("network", "setting", title, *a.ANGLES))
            for n, settings in data.items():
                for k, rows in settings.items():
                    for i, row in enumerate(rows, int(title == "population")):
                        table.writerow((n, k, i, *row))
    with (root / "fresh.csv").open("w", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        keys = tuple(fresh[a.FOLLOW[0]]["quarter"][0])
        table.writerow(("network", "setting", "angle", *keys))
        for n, settings in fresh.items():
            for k, rows in settings.items():
                for j, row in enumerate(rows):
                    table.writerow((n, k, a.ANGLES[j], *(row[key] for key in keys)))
    for k, series in summary["frequencies"].items():
        print(k, *(round(100 * x, 2) for x in series[-1]))
    for k, info in summary["contrasts"].items():
        print(k, *(round(x, 3) for x in (info["mean"], *info["interval"])))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    report(parser.parse_args().root)
