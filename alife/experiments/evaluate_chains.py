"""Measure how many neutral consumers pass on an earlier preference."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves, paired_estimate
from alife.experiments.archive import load, save
from alife.experiments.chains import (
    CONDITIONS,
    DEFAULT,
    TYPES,
    Pairs,
    archive,
    decode,
    schedule,
    sequence,
)
from alife.experiments.observation import (
    MODEL,
    ROOT,
    SEEDS,
    resident,
    restore_observer,
)

BOOT = 145043


def probability(x, shape):
    y = torch.as_tensor(x, dtype=torch.float64)
    if y.shape != shape or not y.isfinite().all() or y.min() < 0 or y.max() > 1.000001:
        raise ValueError("Invalid probability")
    return y


def score(cfg, payload):
    n = cfg.length + 1
    first = torch.as_tensor(payload["rich"])
    if (
        first.shape != (cfg.pairs, 4)
        or first.dtype != torch.bool
        or not first.sum(-1).eq(2).all()
        or set(payload["runs"]) != set(CONDITIONS)
    ):
        raise ValueError(
            "Need the two founder assignments and all observation conditions"
        )
    helps = torch.stack([first, ~first], 1)[None].expand(n, -1, -1, -1)
    summaries = {}
    intact = None
    for label in CONDITIONS:
        data = payload["runs"][label]
        x = decode(data["meals"])
        p = probability(data["first"], (n,))
        final = probability(data["final"], (cfg.pairs,))
        if (
            x.shape != (n, cfg.pairs, 2, 8)
            or abs(float(p[0]) - 0.5) > 2e-7
            or abs(float(final.mean() - p[-1])) > 1e-10
            or not x[0, :, 0, 0].eq(x[0, :, 1, 0]).all()
        ):
            raise ValueError(
                "Invalid intake sequence, before-experience choice or endpoint"
            )
        same = x[:, :, 0].eq(x[:, :, 1]).all(-1)
        if (same[:-1] & ~same[1:]).any() or (
            (final - 0.5).abs()[same[-2]] > 2e-7
        ).any():
            raise ValueError("An effect propagated past identical histories")
        if intact is None:
            intact = x
            base = p
        elif not torch.equal(x[0], intact[0]):
            raise ValueError("Different founders across conditions")
        if label == "broken" and (
            not torch.equal(intact[: cfg.cut], x[: cfg.cut])
            or not torch.equal(base[: cfg.cut], p[: cfg.cut])
            or not same[cfg.cut :].all()
            or ((p[cfg.cut :] - 0.5).abs() > 2e-7).any()
            or ((final - 0.5).abs() > 2e-7).any()
        ):
            raise ValueError(
                "The interrupted link failed to isolate the rest of the chain"
            )
        if label == "hidden" and (
            not torch.equal(x[1, ..., 0], intact[1, ..., 0]) or p[1] != base[1]
        ):
            raise ValueError("Hiding own depletion changed the first intake")
        good = helps.gather(-1, x).double()
        summaries[label] = {
            "probability": p.tolist(),
            "sampled": good[..., 0].mean((1, 2)).tolist(),
            "all_meals": good.mean((1, 2, 3)).tolist(),
            "different": (~same).double().mean(1).tolist(),
            "repeat": x[1:, ..., 0].eq(x[:-1, ..., -1]).double().mean((1, 2)).tolist(),
            "within": x[..., 1:].eq(x[..., :1]).double().mean((1, 2, 3)).tolist(),
        }
    return summaries


def evaluate(
    cfg,
    index,
    method,
    root,
    founder,
    digest,
    out,
    device,
    cache,
    *,
    resume=False,
    audit=False,
):
    series = schedule(method, index, cfg.length)
    sources = {}
    for key in dict.fromkeys(series):
        m, seed = key
        path = root / f"{m}-{seed}.json.gz"
        if key not in cache:
            visitor, settings = restore_observer(path, m, seed, device)
            if settings["source"] != digest:
                raise ValueError("Observer trained with a different resident")
            cache[key] = visitor, sha256(path.read_bytes()).hexdigest()
        sources[path.stem] = cache[key][1]
    settings = {
        "cfg": asdict(cfg),
        "index": index,
        "method": method,
        "controllers": [list(x) for x in series],
        "founder": digest,
        "sources": sources,
    }
    dest = out / f"{method}-{SEEDS[index]}.json.gz"
    cached = audit or (resume and dest.exists())
    if cached:
        record = load(dest)
        if record["settings"] != settings:
            raise ValueError("Unexpected sources or chain ordering")
        payload = record["data"]
    else:
        pairs = Pairs(cfg, index, device)
        people = [cache[k][0] for k in series]
        payload = {
            "rich": pairs.benefit[: cfg.pairs, 0].tolist(),
            "runs": {
                k: archive(cfg, *sequence(pairs, founder, people, k))
                for k in CONDITIONS
            },
        }
    results = score(cfg, payload)
    if not cached:
        save(
            dest,
            {
                "settings": settings,
                "device": str(device),
                "torch": str(torch.__version__),
                "data": payload,
            },
        )
    return results


def summarize(records, seeds):
    estimates = {}
    for method in TYPES:
        by_fit = [row[method] for row in records]

        def values(condition, metric, by_fit=by_fit):
            return torch.tensor(
                [v[condition][metric] for v in by_fit], dtype=torch.float64
            )

        average = {
            k: {m: values(k, m).mean(0).tolist() for m in by_fit[0][k]}
            for k in CONDITIONS
        }
        both = {}
        for alt in ("broken", "hidden"):
            contrasts = {
                k: values("intact", k) - values(alt, k) for k in by_fit[0]["intact"]
            }
            if method == "mixed":
                both[alt] = {"differences": contrasts["probability"][:, -1].tolist()}
            else:
                both[alt] = {
                    "first": paired_estimate(
                        contrasts["probability"][:, -1], seed=BOOT
                    ),
                    "curves": paired_curves(contrasts, seed=BOOT, repeats=32768),
                }
        estimates[method] = {"means": average, "intact_minus": both}
    return {"seeds": list(seeds), "fits": records, "statistics": estimates}


def study(
    root, teachers, out, device, *, cfg=DEFAULT, seeds=SEEDS, resume=False, audit=False
):
    founder, digest = resident(teachers, MODEL, device)
    start = monotonic()
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose distinct model indices")
    cache = {}
    fits = []
    for seed in seeds:
        result = {}
        for method in TYPES:
            r = evaluate(
                cfg,
                SEEDS.index(seed),
                method,
                root,
                founder,
                digest,
                out,
                device,
                cache,
                resume=resume,
                audit=audit,
            )
            result[method] = r
            print(
                seed,
                method,
                *(round(r[k]["probability"][-1], 5) for k in CONDITIONS),
                round(r["intact"]["different"][-1], 5),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        fits.append(result)
    summary = summarize(fits, seeds)
    if tuple(seeds) == SEEDS and cfg == DEFAULT:
        path = out / "summary.json"
        if audit:
            if load(path) != summary:
                raise ValueError(
                    "Derived transmission summary differs from raw measurements"
                )
        else:
            save(path, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/observation/policies"))
    p.add_argument("--teachers", type=Path, default=ROOT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/chains"))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    study(**vars(p.parse_args()))
