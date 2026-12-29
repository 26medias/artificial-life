"""Evaluate new single-source policies on incoming routes and paired signal swaps."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from alife.analysis import incoming as a
from alife.analysis.estimates import paired_blocks
from alife.experiments import heading as h
from alife.experiments.archive import load, save
from alife.probes.approaches import approach

OUT = h.OUT / "evaluation"
COUNT = 512
BOOT = 887201


def trial(
    seed,
    *,
    count=COUNT,
    policy_root=h.POLICIES,
    root=h.ROOT,
    out=OUT,
    audit=False,
    reproduce=False,
    resume=False,
):
    if (
        seed not in h.SEEDS
        or type(count) is not int
        or count < 1
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError(
            "Use a fresh heading fit, positive trial count and one archive operation"
        )
    worlds = approach(seed + 750000, count)
    path = out / f"{seed}.json.gz"
    cfg = {
        "seed": seed,
        "world_seed": seed + 750000,
        "worlds": count,
        "moves": a.p.MOVES,
        "source": hashlib.sha256(
            (policy_root / f"{seed}.json.gz").read_bytes()
        ).hexdigest(),
        "encoder": hashlib.sha256(
            (root / f"{seed - h.FITS.offset}.json.gz").read_bytes()
        ).hexdigest(),
        "host": hashlib.sha256(repr(worlds).encode()).hexdigest(),
        "arms": list(a.arms()),
    }
    reading = audit or reproduce or (resume and path.exists())
    if reading:
        record = load(path)
        if record["settings"] != cfg:
            raise ValueError("A fit, route or intervention changed")
        commands = record["commands"]
    if not reading or reproduce:
        actor = h.FITS.read(seed, policies=policy_root, root=root)
        _, eye = h.restore_sensor(root, seed - h.FITS.offset)
        fresh = a.measure(eye, actor, worlds)
        if reproduce and commands != fresh:
            raise ValueError("A transfer altered the recorded command history")
        commands = fresh
    result = a.summarize(worlds, commands, independent=audit)
    if not reading:
        save(
            path,
            {"settings": cfg, "commands": commands, "torch": str(torch.__version__)},
        )
    print(
        seed,
        *[
            f"{k}={result[k][0]:.5f}"
            for k in (
                a.MAIN,
                "aligned.intact.score",
                "side.intact.score",
                "aligned.both-intact.score",
                "side.both-intact.score",
            )
        ],
        flush=True,
    )
    return result


def study(*, seeds=h.SEEDS, out=OUT, **options):
    if not seeds or len(seeds) != len(set(seeds)) or set(seeds) - set(h.SEEDS):
        raise ValueError("Use each trainable start once")
    results = {seed: trial(seed, out=out, **options) for seed in seeds}
    if set(seeds) != set(h.SEEDS):
        return results
    summary = paired_blocks(results, h.SEEDS, development=0, seed=BOOT)
    path = out / "summary.json"
    if options.get("audit") or options.get("reproduce"):
        if load(path) != summary:
            raise ValueError("Measurements changed")
    else:
        save(path, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=h.ROOT)
    parser.add_argument("--policy-root", type=Path, default=h.POLICIES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=h.SEEDS, default=h.SEEDS
    )
    ops = parser.add_mutually_exclusive_group()
    for name in ("audit", "resume", "reproduce"):
        ops.add_argument("--" + name, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
