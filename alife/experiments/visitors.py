"""Can opposite experiences change which of two visitors reaches a moving body?"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import visitors as a
from alife.analysis.estimates import paired_blocks
from alife.experiments import risk as r
from alife.experiments.archive import load, save
from alife.experiments.visual_trials import POLICIES

OUT = Path("runs/visitors")
SEEDS = r.SEEDS
BOOT = 259201
COUNT = 1024


def settings(policy, count, policies, root):
    def digest(file):
        return hashlib.sha256(file.read_bytes()).hexdigest()

    return {
        "policy": policy,
        "controller": digest(policies / f"buffered-{policy}.json.gz"),
        "encoder": digest(root / f"history-{policy - 38000}.json.gz"),
        "worlds": count,
        "seed": policy + 100500,
        "law": asdict(a.LAW),
        "paths": list(a.v.PATHS),
        "needs": [[k, *a.NEEDS[k]] for k in a.NEED],
        "arms": list(a.ARMS),
        "geometry": {
            name: getattr(a.v, name)
            for name in (
                "RADIUS",
                "DISC",
                "RANGE",
                "SPEED",
                "THRUST",
                "FIRST",
                "DISTANCE",
                "ERROR",
                "STEPS",
            )
        },
    }


def trial(
    policy,
    *,
    policies=POLICIES,
    root=r.ROOT,
    out=OUT,
    device="cpu",
    count=COUNT,
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((resume, audit, reproduce)) > 1 or policy not in SEEDS:
        raise ValueError("Use a fitted buffered brain and one archive operation")
    t0 = monotonic()
    cfg = settings(policy, count, policies, root)
    path = out / f"{policy}.json.gz"
    case = a.v.draw(cfg["seed"], count)
    saved = audit or reproduce or (resume and path.exists())
    if saved:
        old = load(path)
        if old["settings"] != cfg:
            raise ValueError("Changed steering, sensory model, or visit")
        raw = old["commands"]
    if not saved or reproduce:
        brain = r.read(policies, "buffered", policy, root=root).to(device)
        fresh = a.measure(brain, case.to(device))
        if reproduce and fresh != raw:
            raise ValueError("A command or first contact changed")
        raw = fresh
    result = a.describe(raw, case)
    if not saved:
        save(
            path,
            {
                "settings": cfg,
                "commands": raw,
                "torch": str(torch.__version__),
                "device": str(device),
            },
        )
    print(
        policy,
        "choice",
        round(result[a.MAIN][0], 6),
        "switch",
        round(result["straight.frail.same.switch"][0], 6),
        "seconds",
        round(monotonic() - t0, 2),
        flush=True,
    )
    return result


def study(*, seeds=SEEDS, out=OUT, **options):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(SEEDS):
        raise ValueError("Use distinct fitted controllers")
    results = {policy: trial(policy, out=out, **options) for policy in seeds}
    if set(seeds) == set(SEEDS):
        summary = paired_blocks(results, SEEDS, seed=BOOT, development=1)
        path = out / "summary.json"
        if options.get("audit") or options.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Changed visit estimates")
        else:
            save(path, summary)
        return summary
    return results


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--policies", type=Path, default=POLICIES)
    parser.add_argument("--root", type=Path, default=r.ROOT)
    parser.add_argument("--device", default="cpu")
    modes = parser.add_mutually_exclusive_group()
    for name in ("resume", "audit", "reproduce"):
        modes.add_argument("--" + name, action="store_true")
    study(**vars(parser.parse_args()))
