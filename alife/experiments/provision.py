"""Find the slowest replenishment that allows repeated births at threshold ten."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch

from alife.experiments import brood as b
from alife.experiments.archive import load, save

OUT = Path("runs/brood/provision")
RATES = (0.3, 0.35, 0.375, 0.4, 0.425, 0.45, 0.5)


def case(out, root, mode, body, rate, *, life, design, block, resume, audit, reproduce):
    births, live = [], []
    for fit in b.FIT:
        model = b.h.read(root, mode, fit)
        cfg = b.settings(fit, mode, root, life, design, block)
        cfg.pop("thresholds")
        cfg.pop("bodies")
        cfg.update(rate=rate, body=body)
        path = out / f"{fit}-{mode}-{body}-{rate:g}.json"
        use = audit or reproduce or (resume and path.exists())
        if use:
            saved = load(path)
            if saved["settings"] != cfg:
                raise ValueError("Changed source or supply")
            row = saved["counts"]
        if not use or reproduce:
            sim = b.engine(model, body, life, mutation=0.0, regrowth=rate)
            current = b.calibration(sim, cfg["seed"], design, block=block)
            if reproduce and current != row:
                raise ValueError("Calibration counts changed")
            row = current
        a, n = b.inspect(row, life, design)
        if not use:
            save(
                path, {"settings": cfg, "counts": row, "torch": str(torch.__version__)}
            )
        live.extend(a)
        births.extend(n)
    result = {"occupied": sum(live), "median": statistics.median(births)}
    print(mode, body, rate, result, flush=True)
    return result


def study(
    out=OUT,
    *,
    root=b.ROOT,
    life=b.LIFE,
    design=b.PILOT,
    block=b.BLOCK,
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((audit, resume, reproduce)) > 1:
        raise ValueError("Choose a single archive operation")
    args = {
        "out": out,
        "root": root,
        "life": life,
        "design": design,
        "block": block,
        "audit": audit,
        "resume": resume,
        "reproduce": reproduce,
    }
    chosen = None
    rates = {}
    for x in RATES:
        row = case(mode="immediate", body="anchor", rate=x, **args)
        rates[f"{x:g}"] = row
        if (
            chosen is None
            and row["occupied"] >= design.worlds
            and row["median"] >= 2 * life.founders
        ):
            chosen = x
    verify = {}
    if chosen is not None:
        for mode in b.MODES:
            for body in b.BODIES:
                if mode == "immediate" and body == "anchor":
                    continue
                verify[f"{mode}.{body}"] = case(
                    mode=mode, body=body, rate=chosen, **args
                )
    result = {"chosen": chosen, "rates": rates, "verify": verify}
    path = out / "summary.json"
    if audit or reproduce:
        if result != load(path):
            raise ValueError("Changed calibration summary")
    else:
        save(path, result)
    print("chosen", chosen)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=b.ROOT)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
