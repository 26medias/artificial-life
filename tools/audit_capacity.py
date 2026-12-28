"""Audit competition records, then contrast laws without pooling individuals."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch

from alife.experiments.capacity import LAW, MODES, TRAITS
from alife.experiments.evaluate_navigation import save
from alife.experiments.navigation import SEEDS


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


def require(test, message):
    if not test:
        raise ValueError(message)


def close(a, b, message, *, tol=1e-4):
    if not torch.allclose(a, b, atol=tol, rtol=0):
        raise ValueError(message)


def stats(x):
    x = list(map(float, x))
    return {
        "n": len(x),
        "mean": mean(x) if x else None,
        "se": stdev(x) / math.sqrt(len(x)) if len(x) > 1 else None,
    }


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def validate(raw):
    law, mode = raw["law"], raw["mode"]
    cfg = raw["commons"]
    require(law in LAW and mode in (*MODES, "garden"), "Unknown condition")
    require(cfg["predictable"] == (law == "stable"), "Wrong assignment law")
    require(cfg["upkeep"] == (0 if mode == "free" else 0.0008), "Wrong fee")
    if mode != "garden":
        require(raw["redraw"] == (mode == "redrawn"), "Wrong inheritance")
        require(
            raw["intervention"] == ("no_recall" if mode == "blocked" else "intact"),
            "Wrong controller",
        )
    require(raw["worlds"] > 0, "Empty evaluation")


def analyze(raw):
    validate(raw)
    w = raw["worlds"]
    times = raw["times"]
    steps = times[-1]
    h = {k: tensor(x) for k, x in raw["history"].items()}
    t = {k: tensor(x) for k, x in raw["totals"].items()}
    n = h["size"]
    require(
        n.shape == (len(times), w) and times[0] == 0 and times == sorted(set(times)),
        "Invalid history",
    )
    require(
        all(x.shape == (w,) and x.isfinite().all() for x in t.values()), "Bad total"
    )
    require(
        (n[0] == 9).all() and (n >= 0).all() and n.max() <= raw["slots"],
        "Invalid census",
    )
    require(not ((n[1:] > 0) & (n[:-1] == 0)).any(), "Spontaneous recolonization")
    live = n[-1] > 0
    horizon = steps * raw["slots"]
    require(
        (t["exposure"] >= 9).all() and t["exposure"].max() <= horizon,
        "Invalid exposure",
    )
    close(n[0] + t["births"] - t["deaths"], n[-1], "Broken population totals")
    close(
        tensor(raw["starting_balance"]) + t["gain"] - t["lost"],
        tensor(raw["final_balance"]),
        "Broken energy totals",
        tol=0.01,
    )
    require(
        (t["spent"] <= t["lost"] + 0.001).all()
        and (t["spent"] + 0.001 >= t["maintenance"]).all(),
        "Energy ledger",
    )
    hazards = torch.stack([t[k] for k in ("expired", "injured", "starved")])
    require(
        (hazards.sum(0) >= t["deaths"]).all()
        and (hazards.amax(0) <= t["deaths"]).all(),
        "Missing cause of death",
    )
    require(
        (t["full"] <= steps).all()
        and (t["simultaneous"] * 2 <= t["gain"] + t["harm"]).all(),
        "Invalid crowding",
    )
    counts = torch.arange(9, dtype=n.dtype)
    curves = {}
    for k in ("lineage", *TRAITS):
        bins = h[k]
        require(
            bins.shape == (*n.shape, 9) and (bins >= 0).all() and (bins[0] == 1).all(),
            "Incomplete bins",
        )
        close(bins.sum(-1), n, "Mismatched census")
        if k == "lineage":
            require(
                not ((bins[1:] > 0) & (bins[:-1] == 0)).any(),
                "Reappearing extinct lineage",
            )
            continue
        founder = tensor(raw["founders"][k])
        require((founder.sort(-1).values == counts).all(), "Wrong founder distribution")
        curve = (bins @ counts) / n.clamp_min(1)
        curves[k] = curve
        terms = sum(t[f"{k}_{a}"] for a in ("birth", "death", "transmission"))
        close(terms[live], curve[-1, live] - 4, "Unexplained trait change")
    require(
        (h["occupied"] <= curves["memory_capacity"] + 1e-5).all(),
        "Excess private associations",
    )
    require((h["occupied"] >= 0).all(), "Negative occupancy")
    return n, h, t, curves


def summarize(raw):
    n, h, t, curves = analyze(raw)
    live = n[-1] > 0
    capacity = curves["memory_capacity"]
    neutral = curves["marker"]
    dist = h["memory_capacity"][-1] / n[-1, :, None].clamp_min(1)
    per_tick = []
    for i, tick in enumerate(raw["times"]):
        at = n[i] > 0
        per_tick.append(
            {
                "tick": tick,
                "size": float(n[i].mean()),
                "extinct": int((~at).sum()),
                "capacity": stats(capacity[i, at])["mean"],
                "marker": stats(neutral[i, at])["mean"],
                "occupied": stats(h["occupied"][i, at])["mean"],
            }
        )
    result = {
        "policy": raw["policy"],
        "law": raw["law"],
        "mode": raw["mode"],
        "worlds": raw["worlds"],
        "seed": raw["seed"],
        "history": per_tick,
        "generation": stats(h["generation"][-1, live]),
        "lineages": stats((h["lineage"][-1, live] > 0).sum(-1)),
        "surviving_entries_per_founder": stats(n[-1] * capacity[-1] / 9),
        "capacity": stats(capacity[-1, live]),
        "marker": stats(neutral[-1, live]),
        "excess": stats((capacity[-1] - neutral[-1])[live]),
        "distribution": dist[live].mean(0).tolist() if live.any() else None,
        "crowding": float(t["full"].mean()) / raw["times"][-1],
        "totals": {k: float(v.sum()) for k, v in t.items() if not k.startswith(TRAITS)},
        "terms": {k: stats(v[live]) for k, v in t.items() if k.startswith(TRAITS)},
    }
    return result, {
        "live": live,
        "capacity": capacity[-1],
        "marker": neutral[-1],
        "per_founder": n[-1] * capacity[-1] / 9,
        "distribution": dist,
    }


def dosages(raw):
    validate(raw)
    n, steps = raw["worlds"], raw["steps"]
    rows = {}
    require(set(raw["dose"]) == {str(i) for i in range(9)}, "Missing intervention")
    for key, items in raw["dose"].items():
        d = {k: tensor(v) for k, v in items.items()}
        require(
            all(
                v.shape == (n,) and v.isfinite().all() and (v >= 0).all()
                for v in d.values()
            ),
            "Garden metrics",
        )
        close(
            d["lineage"],
            1 + d["lineage_births"] - d["lineage_deaths"],
            "Unaccounted members",
        )
        require(
            (d["alive"] <= d["lineage"]).all()
            and (d["alive"] <= 1).all()
            and (d["lived"] <= steps).all(),
            "Garden survival",
        )
        require(
            (d["occupied"] <= d["lived"] * int(key)).all(), "Impossible recall count"
        )
        require((d["births"] <= d["lineage_births"]).all(), "Wrong parent totals")
        rows[int(key)] = d
    return {
        "policy": raw["policy"],
        "law": raw["law"],
        "seed": raw["seed"],
        "worlds": n,
        "steps": steps,
        "dose": [{k: stats(v) for k, v in rows[i].items()} for i in range(9)],
        "four_minus_zero": {k: stats(v - rows[0][k]) for k, v in rows[4].items()},
    }


def paired(stable, random):
    both = stable["live"] & random["live"]
    return {
        **{k: stats((stable[k] - random[k])[both]) for k in ("capacity", "marker")},
        "per_founder": stats(stable["per_founder"] - random["per_founder"]),
    }


def audit(root, seeds=SEEDS, *, inherited_only=False):
    modes = ("inherited",) if inherited_only else MODES
    reports, gardens, pairs = [], [], []
    for seed in seeds:
        rows = {}
        for law in LAW:

            def fetch(mode, law=law, seed=seed):
                raw = load(root / f"{law}-{mode}-{seed}.json.gz")
                require(
                    (raw["policy"], raw["mode"], raw["law"]) == (seed, mode, law),
                    "Mislabeled data",
                )
                return raw

            if not inherited_only:
                gardens.append(dosages(fetch("garden")))
            for mode in modes:
                r, vec = summarize(fetch(mode))
                rows[law, mode] = vec
                reports.append(r)
        for mode in modes:
            comp = paired(rows["stable", mode], rows["random", mode])
            pairs.append({"policy": seed, "mode": mode, **comp})
    require(
        len({(r["worlds"], r["seed"], r["history"][-1]["tick"]) for r in reports}) == 1,
        "Mismatched simulation designs",
    )
    require(
        inherited_only
        or len({(r["worlds"], r["seed"], r["steps"]) for r in gardens}) == 1,
        "Mismatched dosage designs",
    )
    return {"populations": reports, "gardens": gardens, "paired": pairs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/capacity/raw"))
    p.add_argument("--out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--inherited-only", action="store_true")
    args = p.parse_args()
    result = audit(args.root, args.seeds, inherited_only=args.inherited_only)
    if args.out:
        save(args.out, result)
    elif (args.root.parent / "summary.json").exists():
        load_summary = json.loads((args.root.parent / "summary.json").read_text())
        require(load_summary == result, "Aggregates do not match ledger")
    for r in result["populations"]:
        print(
            r["policy"],
            r["law"],
            r["mode"],
            "surviving",
            r["capacity"]["n"],
            "mean",
            r["capacity"]["mean"],
            "neutral",
            r["marker"]["mean"],
        )
    for r in result["gardens"]:
        print(r["policy"], r["law"], "four minus zero", r["four_minus_zero"]["lineage"])
