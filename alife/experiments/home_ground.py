"""Test local competitive advantage by transplanting paired descendants."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import home_ground as test
from alife.analysis.estimates import paired_blocks
from alife.experiments import disposition as d
from alife.experiments.archive import load, save
from alife.experiments.evaluate_disposition import POPULATIONS

OUT = Path("runs/home-ground")
TICKS = (64, 128, 256, 512)
BOOT = 258201


def trial(
    policy,
    regime,
    *,
    out=OUT,
    populations=POPULATIONS,
    policies=d.n.POLICIES,
    root=d.n.r.ROOT,
    source=d.DESIGN,
    seed_offset=0,
    ticks=TICKS,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((resume, audit, reproduce)) > 1:
        raise ValueError("Select one archive operation")
    started = monotonic()
    design = replace(source, ticks=ticks)
    path = out / f"{regime}-{policy}.json.gz"
    original = populations / path.name
    if original.resolve() == path.resolve():
        raise ValueError("Keep the original populations separate")
    cfg = d.settings(policy, regime, source, policies, root, seed_offset=seed_offset)
    raw, history = d.read(original, cfg, source)
    seed = policy + 90500 + seed_offset
    census = d.condition("stable", design)
    sampling = policy + 80500 + seed_offset
    founders = test.sample(history, design.founders, sampling)
    settings = {
        "population": cfg,
        "source": hashlib.sha256(original.read_bytes()).hexdigest(),
        "sampling": sampling,
        "contest": d.n.settings(policy, seed, census.scene, design, policies, root),
        "opponents": list(test.OPPONENTS),
        "grounds": list(test.GROUNDS),
        "columns": list(test.COLUMNS),
        "reciprocal": True,
        "mutation": 0,
    }
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        record = load(path)
        if record["settings"] != settings:
            raise ValueError("Changed population, brain, or contest")
        data = record["data"]
    if not reuse or reproduce:
        brain = d.n.r.read(policies, "buffered", policy, root=root).to(device)
        fresh = test.run(brain, census, founders, seed, design, capture=capture)
        if reproduce and fresh != data:
            raise ValueError("Contest events or commands changed")
        data = fresh
    results = test.summarize(data, founders, census, design)
    if not reuse:
        save(
            path,
            {
                "settings": settings,
                "data": data,
                "torch": str(torch.__version__),
                "device": str(device),
                "capture": capture,
            },
        )
    print(
        policy,
        regime,
        "occupied",
        results["occupied"][0],
        "home-reversed",
        round(results[test.MAIN][-1], 6),
        "seconds",
        round(monotonic() - started, 1),
        flush=True,
    )
    return results, raw["catalog"]


def study(*, seeds=d.SEEDS, out=OUT, ticks=TICKS, **options):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(d.SEEDS):
        raise ValueError("Use distinct policies")
    rows = {}
    for seed in seeds:
        a, catalog = trial(seed, "stable", out=out, ticks=ticks, **options)
        b, other = trial(seed, "random", out=out, ticks=ticks, **options)
        if catalog != other:
            raise ValueError("Ancestral materials do not match")
        delta = {
            k: None
            if a[k] is None or b[k] is None
            else [i - j for i, j in zip(a[k], b[k], strict=True)]
            for k in a
        }
        rows[seed] = {
            f"{regime}.{k}": v
            for regime, row in (("stable", a), ("random", b), ("stable-random", delta))
            for k, v in row.items()
        }
    if set(seeds) == set(d.SEEDS):
        summary = {
            "ticks": list(ticks),
            **paired_blocks(rows, d.SEEDS, development=1, seed=BOOT),
        }
        path = out / "summary.json"
        if options.get("audit") or options.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Changed estimates")
        else:
            save(path, summary)
        return summary
    return rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    cli = d.n.parser(__doc__)
    cli.set_defaults(out=OUT)
    cli.add_argument("--populations", type=Path, default=POPULATIONS)
    cli.add_argument("--seed-offset", type=int, default=0)
    cli.add_argument("--seeds", type=int, nargs="+", choices=d.SEEDS, default=d.SEEDS)
    study(**vars(cli.parse_args()))
