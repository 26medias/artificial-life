"""Audit first choices, contrasting shared consumption with sensory controls."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.core import Layout
from alife.experiments.archive import load, save
from alife.experiments.observation import (
    METHODS,
    MODEL,
    ROOT,
    SEEDS,
    Fit,
    resident,
    restore_observer,
)
from alife.experiments.observe_trials import WAIT, check, compare
from alife.habitats.shared_patch import Patch

BOOT = 143137
TEST = 143101
ALTERNATE = 409
DEFAULT_FIT = Fit()


def evaluate(
    cfg,
    root,
    teachers,
    out,
    seed,
    worlds,
    device,
    *,
    fit=DEFAULT_FIT,
    resume=False,
    audit=False,
):
    index = SEEDS.index(seed)
    clients = {}
    inputs = []
    for n in (MODEL, ALTERNATE):
        net, digest = resident(teachers, n, device)
        clients[n] = net
        inputs.append(digest)
    visitors = {}
    for method in METHODS:
        path = root / f"{method}-{seed}.json.gz"
        visitor, record = restore_observer(path, method, seed, device)
        if (
            record["teacher"] != MODEL
            or record["source"] != inputs[0]
            or record["training"] != asdict(fit)
            or record["patch"] != asdict(cfg)
        ):
            raise ValueError("Incompatible observer training")
        visitors[method] = visitor
        inputs.append(sha256(path.read_bytes()).hexdigest())
    dest = out / f"exposure-{seed}.json.gz"
    meta = {
        "fit": seed,
        "patch": asdict(cfg),
        "wait": WAIT,
        "seed": TEST + index,
        "worlds": worlds,
        "source": inputs,
        "teachers": list(clients),
    }
    cached = audit or (resume and dest.exists())
    if cached:
        packet = load(dest)
        if packet["settings"] != meta:
            raise ValueError("Wrong observation measurements")
        data = packet["data"]
    else:
        data = {}
        layout = Layout(worlds, 1, torch.device(device))
        for wide, label in ((False, "main"), (True, "six")):
            data[label] = compare(
                cfg, layout, TEST + index, tuple(clients.values()), visitors, wide=wide
            )
    rows = {
        k: check(cfg, data[k], worlds, METHODS, wide=k == "six")
        for k in ("main", "six")
    }
    if not cached:
        save(
            dest,
            {
                "settings": meta,
                "torch": str(torch.__version__),
                "device": str(device),
                "data": data,
            },
        )
    return rows


def means(items):
    if isinstance(items[0], dict):
        return {k: means([row[k] for row in items]) for k in items[0]}
    return torch.as_tensor(items, dtype=torch.float64).mean(0).tolist()


def summarize(rows, seeds):
    report = {"seeds": list(seeds), "fits": rows, "means": means(rows)}
    cases = {}
    for label in ("main", "six"):
        items = [row[label] for row in rows]

        def observe(method, key, items=items):
            return torch.tensor(
                [row["actors"][method][key]["first"] for row in items],
                dtype=torch.float64,
            )

        def contrast(a, b):
            return paired_estimate(a - b, seed=BOOT)

        custom = torch.tensor(
            [r["sources"]["full"]["rule"] for r in items], dtype=torch.float64
        )
        effects = {}
        for method in METHODS:
            full = observe(method, "full")
            base = observe(method, "blank")
            values = {
                f"full_minus_{k}": contrast(full, observe(method, k))
                for k in items[0]["actors"][method]
                if k != "full"
            }
            values["full_minus_rule"] = contrast(full, custom)
            values["full_minus_hybrid"] = contrast(full, observe("hybrid", "full"))
            values["full_minus_recurrent"] = contrast(
                full, observe("recurrent", "full")
            )
            values["blank_minus_chance"] = contrast(base, 0.5)
            if label == "main":
                values["wait_minus_wait_blank"] = contrast(
                    observe(method, "wait"), observe(method, "wait_blank")
                )
                values["reverse_minus_blank"] = contrast(
                    observe(method, "reverse"), base
                )
            effects[method] = values
        cases[label] = effects
    report["effects"] = cases
    return report


def study(
    root, teachers, out, device, *, seeds=SEEDS, worlds=4096, resume=False, audit=False
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use a nonempty set of distinct fits")
    start = monotonic()
    rows = []
    for seed in seeds:
        row = evaluate(
            Patch(),
            root,
            teachers,
            out,
            seed,
            worlds,
            device,
            resume=resume,
            audit=audit,
        )
        rows.append(row)
        a = row["main"]["actors"]["field"]
        print(
            seed,
            *(
                round(a[k]["first"], 5)
                for k in ("full", "blank", "last", "wait", "reverse", "swap_field")
            ),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    summary = summarize(rows, seeds)
    if tuple(seeds) == SEEDS and worlds == 4096:
        path = out / "summary.json"
        if audit and path.exists():
            if load(path) != summary:
                raise ValueError("Published summary differs from reconstructed results")
        else:
            save(path, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("runs/observation/policies"))
    p.add_argument("--teachers", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/observation/evaluation"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    study(**vars(p.parse_args()))
