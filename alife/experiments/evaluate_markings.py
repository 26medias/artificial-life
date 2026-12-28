"""Measure approach to particular markings and effects of transferring them."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments.archive import load, save
from alife.experiments.markings import (
    KEYS,
    KINDS,
    MODES,
    RESIDENTS,
    SLOTS,
    SWAPS,
    Study,
    build,
    collect,
)
from alife.experiments.navigation import SEEDS, read

BOOT = 135029
DEFAULT = Study()
ROOT = Path("results/navigation/policies")
CONDITIONS = tuple(f"{a}_{b}" for a in MODES for b in SWAPS)


def finite(value, shape):
    y = torch.tensor(value, dtype=torch.float64)
    if y.shape != shape or not y.isfinite().all():
        raise ValueError("Wrong or nonfinite result")
    return y


def experience(cfg, kind, data):
    shape = (cfg.worlds, SLOTS)
    last, count, tick = [torch.tensor(data[k]) for k in ("last", "counts", "tick")]
    if any(x.shape != shape or x.dtype != torch.long for x in (last, count, tick)) or (
        last.abs().max() > 1
        or count.min() < 0
        or count.sum(-1).max() > cfg.exposure
        or tick.min() < -1
        or tick.max() >= cfg.exposure
        or not count.le(tick + 1).all()
        or not last.eq(0).eq(count == 0).all()
        or not count.eq(0).eq(tick == -1).all()
    ):
        raise ValueError("Inconsistent contact ledger")
    if kind == "fixed":
        sign = 1 - 2 * torch.arange(SLOTS).remainder(2)
        if not ((last == sign) | (last == 0)).all():
            raise ValueError("Observed transfer inconsistent with the valve")
    approach = finite(data["probe"], shape)
    if approach.abs().max() > 1.000001:
        raise ValueError("Invalid radial command")
    up, down = last > 0, last < 0
    both = up.any(-1) & down.any(-1)

    def mean(mask):
        values = (approach * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        return float(values[both].mean()) if both.any() else None

    a, b = mean(up), mean(down)
    return {
        "both": int(both.sum()),
        "gain": a,
        "loss": b,
        "specificity": a - b if both.any() else None,
        "partners": float((count > 0).double().sum(-1).mean()),
        "repeat": float((count > 1).double().sum(-1).mean()),
        "events": float(count.double().sum(-1).mean()),
    }


def verify(cfg, label, trial):
    x = finite(trial["windows"], (cfg.worlds, 4, len(KEYS)))
    m = dict(zip(KEYS, x.unbind(-1), strict=True))
    final = torch.tensor(trial["final"])
    if final.shape != (cfg.worlds,) or final.dtype != torch.bool:
        raise ValueError("One survival status per world required")
    if (x[..., 1:] < 0).any() or (x[..., 4:] > 1).any():
        raise ValueError("Out-of-range recorded rates")
    for k in KEYS[4:]:
        a = m[k] * cfg.window
        torch.testing.assert_close(a, a.round(), rtol=0, atol=1e-6)
    if (m["positive"] > m["contact"]).any() or (m["negative"] > m["contact"]).any():
        raise ValueError("Energy transfer without contact")
    torch.testing.assert_close(
        m["net"], m["benefit"] - m["loss"] - m["spent"], atol=1e-7, rtol=0
    )
    if not label.startswith("scarce"):
        torch.testing.assert_close(
            m["spent"], cfg.basal + cfg.work * m["move"], atol=1e-8, rtol=0
        )
        if not m["alive"].eq(1).all() or not final.all():
            raise ValueError("Death in a funded world")
    duration = (m["alive"] * cfg.window).sum(-1)
    t = torch.arange(4) * cfg.window
    expected = (duration[:, None] - t).clamp(0, cfg.window)
    torch.testing.assert_close(m["alive"] * cfg.window, expected, atol=1e-6, rtol=0)
    if not final.eq(duration == cfg.steps).all():
        raise ValueError("Census does not match post-decision lifetime")
    if label.startswith("scarce"):
        reserve = cfg.scarce + cfg.window * m["net"].sum(-1)
        if (reserve[~final].abs() > 0.0003).any() or (reserve[final] < -0.0003).any():
            raise ValueError("Limited reserve ledger inconsistent with death")
    return {
        **{
            k: [float(a[:, 0].mean()), float(a[:, -1].mean()), float(a.mean())]
            for k, a in m.items()
        },
        "ticks": float(duration.mean()),
        "survival": float(final.double().mean()),
    }


def check(cfg, kind, data):
    if set(data["branches"]) != set(CONDITIONS):
        raise ValueError("Missing marking transfers")
    return {
        "probe": experience(cfg, kind, data),
        "branches": {k: verify(cfg, k, v) for k, v in data["branches"].items()},
    }


def evaluate(cfg, kind, seed, root, out, device, *, resume, audit):
    path = root / f"hybrid-{seed}.json.gz"
    policy, report = read(path, device)
    if report["seed"] != seed or report["method"] != "hybrid":
        raise ValueError("Wrong navigation fit")
    settings = {
        "study": asdict(cfg),
        "kind": kind,
        "seed": seed,
        "body": asdict(RESIDENTS),
        "source": sha256(path.read_bytes()).hexdigest(),
        "quantities": list(KEYS),
    }
    dest = out / f"{kind}-{seed}.json.gz"
    cached = audit or (resume and dest.exists())
    if cached:
        packet = load(dest)
        if packet["settings"] != settings:
            raise ValueError("Incompatible rehearsal or continuation")
    else:
        sim = build(cfg, policy, kind).to(device)
        packet = {
            "settings": settings,
            "device": str(device),
            "torch": str(torch.__version__),
            "data": collect(sim, cfg),
        }
    results = check(cfg, kind, packet["data"])
    if not cached:
        save(dest, packet)
    return results


def summarize(results, seeds):
    """Pair branches inside each world and fit. Resample only whole fits."""
    output = {}
    for kind in KINDS:
        rows = [results[kind, s] for s in seeds]

        def effect(values):
            return paired_estimate(values, seed=BOOT)

        def contrast(mode, name="net", index=0, *, a, b, rows=rows):
            def value(row, branch):
                x = row["branches"][mode + "_" + branch][name]
                return x[index] if isinstance(x, list) else x

            return torch.tensor(
                [value(r, a) - value(r, b) for r in rows], dtype=torch.float64
            )

        pairs = {}
        for a, b in (
            ("matched", "opposite"),
            ("intact", "opposite"),
            ("intact", "matched"),
        ):
            args = {"a": a, "b": b}
            record = {}
            for index, label in enumerate(("early", "late", "all")):
                full = contrast("full", index=index, **args)
                erase = contrast("erase", index=index, **args)
                record[label] = {
                    "full": effect(full),
                    "erase": effect(erase),
                    "interaction": effect(full - erase),
                }
            for k in ("ticks", "survival"):
                record[k] = effect(contrast("scarce", k, **args))
            pairs[a + "_vs_" + b] = record
        specificity = [r["probe"]["specificity"] for r in rows]
        output[kind] = {
            "fits": rows,
            "comparisons": pairs,
            "specificity": (effect(specificity) if None not in specificity else None),
        }
    return {
        "seeds": list(seeds),
        "windows": ["early", "late", "all"],
        "populations": output,
    }


def study(
    root,
    out,
    device,
    *,
    cfg=DEFAULT,
    seeds=SEEDS,
    resume=False,
    audit=False,
    partial=False,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct navigator fits")
    records = {}
    start = monotonic()
    for seed in seeds:
        for kind in KINDS:
            record = evaluate(
                cfg, kind, seed, root, out, device, resume=resume, audit=audit
            )
            records[kind, seed] = record
            print(
                kind,
                seed,
                "paired histories",
                record["probe"]["both"],
                "net",
                *[
                    round(record["branches"]["full_" + key]["net"][0], 7)
                    for key in SWAPS
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    if partial:
        return
    summary = summarize(records, seeds)
    dest = out / "summary.json"
    if audit:
        if load(dest) != summary:
            raise ValueError("Summary does not match its source trials")
    else:
        save(dest, summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/markings"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.device,
        seeds=args.seeds,
        resume=args.resume,
        audit=args.audit,
        partial=args.partial,
    )


if __name__ == "__main__":
    main()
