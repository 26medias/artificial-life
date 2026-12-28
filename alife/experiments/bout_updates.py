"""Account for changes in two-choice log odds on already recorded histories."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from alife.experiments import evaluate_bouts as e
from alife.experiments.archive import load, save


def explain(pre, after, settings):
    """Additive decomposition on the actual path. No alternative actions sampled."""
    rates = settings.rates
    if rates.discount or rates.trace:
        raise ValueError("Use immediate reward and zero trace")
    record = torch.cat((pre, after)).double()
    if (
        record.ndim != 3
        or record.shape[-1] != 3
        or len(pre) < 1
        or len(after) < 2
        or not record.isfinite().all()
        or (record[..., 0] <= 0).any()
        or (record[..., 0] >= 1).any()
        or not ((record[..., 1] == 0) | (record[..., 1] == 1)).all()
    ):
        raise ValueError("Need a past and at least two decisions with finite log odds")
    p, chosen, meal = record.unbind(-1)
    # Inverting probabilities rounded near one would amplify measurement
    # noise. Rebuild the log odds forward from the symmetric first choice.
    odds = [torch.zeros_like(p[0])]
    critic = torch.zeros_like(p[0])
    terms = []
    for t in range(len(record) - 1):
        error = meal[t] / settings.unit - critic
        decay = (rates.retention - 1) * odds[t]
        credit = 2 * rates.actor * error * (chosen[t] - odds[t].sigmoid())
        candidate = odds[t] + decay + credit
        bound = rates.max_norm * 2**0.5
        clip = candidate.clamp(-bound, bound) - candidate
        odds.append(candidate + clip)
        terms.append(
            torch.stack(
                (decay, credit * chosen[t], credit * (1 - chosen[t]), clip),
                -1,
            )
        )
        critic = (rates.retention * critic + rates.critic * error).clamp(
            -rates.max_norm, rates.max_norm
        )
    parts = torch.stack(terms)
    odds = torch.stack(odds)
    residual = (odds.sigmoid() - p).abs().max()
    if residual > 1e-5:
        raise ValueError("Credit terms fail to account for the observed change")
    totals = parts[len(pre) :].mean(1).cumsum(0)
    averages = after[..., 0].double().mean(1)
    zeros = torch.zeros_like(totals[:1])
    return {
        "probability": averages.tolist(),
        "log_odds": odds[len(pre) :].mean(1).tolist(),
        "maximum_error": float(residual),
        **{
            k: v.tolist()
            for k, v in zip(
                ("decay", "rough", "smooth", "clip"),
                torch.cat((zeros, totals)).unbind(-1),
                strict=True,
            )
        },
    }


COURSE = e.Course()


def report(root, cfg=COURSE):
    rows = {}
    for seed in e.SEEDS:
        d = load(root / f"bouts-{seed}.json.gz")
        if d["settings"]["config"] != asdict(cfg) or d["settings"]["seed"] != seed:
            raise ValueError("Changed decision schedule")
        rows[str(seed)] = {}
        for k in e.TYPES:
            path = d["results"]["paths"][k]
            pre, after = (
                torch.tensor(path[key]["history"], dtype=torch.float64)
                for key in ("pre", "switch")
            )
            if pre.shape != (cfg.pre, cfg.worlds, 3) or after.shape != (
                cfg.post,
                cfg.worlds,
                3,
            ):
                raise ValueError("Incomplete private records")
            rows[str(seed)][k] = explain(pre, after, cfg.settings)

    results = {}
    for k in e.TYPES:
        selected = [rows[str(s)][k] for s in e.SEEDS[1:]]
        means = {
            name: torch.tensor([r[name] for r in selected], dtype=torch.float64).mean(0)
            for name in selected[0]
            if name != "maximum_error"
        }
        change = means["probability"] - 0.5
        crossings = torch.where(change * change[0] < 0)[0]
        crossing = int(crossings[0]) if len(crossings) else None
        results[k] = {
            "first_crossing": crossing,
            "maximum_error": max(r["maximum_error"] for r in selected),
            "means": {name: v.tolist() for name, v in means.items()},
        }
    return {"fits": rows, "followup": list(e.SEEDS[1:]), "analysis": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/bouts"))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    result = report(args.root)
    for k, item in result["analysis"].items():
        print(k, item["first_crossing"], item["maximum_error"])
        for t in (0, 2, 10, 34):
            print(t, *(f"{key}={v[t]:.5f}" for key, v in item["means"].items()))
    path = args.root / "updates.json"
    if args.audit:
        if load(path) != result:
            raise ValueError("Changed decomposition")
    else:
        save(path, result)
