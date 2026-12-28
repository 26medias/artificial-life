"""Independently change vision in a single founding family and its companions."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import mixed_travel as m
from alife.experiments.archive import load, save

OUT = Path("runs/companions")
DESIGN = replace(m.DESIGN, worlds=512, seed=181101)
BOOT = 181201
TYPES = ("ordinary", "masked", "adapted")
PAIRS = tuple(product(TYPES, repeat=2))
SEEDS = m.p.SEEDS
METRICS = (
    "tag_body_ticks",
    "share",
    "tag_founders",
    "tag_births",
    "tag_received",
    "tag_captured",
    "tag_starved",
    "tag_expired",
    "tag_close_rate",
    "tag_aligned_rate",
    "body_ticks",
    "active",
)


def phenotype(weights, name):
    if name not in TYPES:
        raise ValueError("Unknown combination of movement and optics")
    return weights["occluded" if name == "adapted" else "both"], name == "ordinary"


def build(weights, hunter, focal, others, *, device="cpu", life=m.s.LIFE):
    return m.pair(
        phenotype(weights, focal),
        phenotype(weights, others),
        hunter,
        1,
        "lethal",
        device=device,
        life=life,
    )


def contrast(cells):
    """Differences between marked families with the same background."""
    if set(cells) != set(PAIRS):
        raise ValueError("Cross each focal phenotype with all three neighborhoods")
    vals = {}
    for focal, background in PAIRS:
        for metric in METRICS:
            x = torch.tensor(cells[focal, background][metric], dtype=torch.float64)
            vals[f"{focal}.{background}.{metric}"] = x
    for other in TYPES[1:]:
        for metric in METRICS:
            for background in TYPES:
                vals[f"vs_{other}.{background}.{metric}"] = (
                    vals[f"ordinary.{background}.{metric}"]
                    - vals[f"{other}.{background}.{metric}"]
                )
            vals[f"vs_{other}.interaction.{metric}"] = (
                vals[f"vs_{other}.ordinary.{metric}"]
                - vals[f"vs_{other}.{other}.{metric}"]
            )
    return {k: v.tolist() for k, v in vals.items()}


def summarize(fits, design=DESIGN, *, repeats=32768):
    if set(fits) != set(SEEDS):
        raise ValueError("Incomplete set of searches")
    data = {
        k: torch.tensor([fits[s][k] for s in SEEDS[1:]], dtype=torch.float64)
        for k in fits[SEEDS[0]]
    }
    return {
        "seeds": list(SEEDS),
        "later": list(SEEDS[-2:]),
        "ticks": list(design.schedule),
        "fits": {str(k): fits[k] for k in SEEDS},
        "last_two": {k: x[-2:].mean(0).tolist() for k, x in data.items()},
        "intervals": paired_curves(data, seed=BOOT, repeats=repeats),
    }


def check(data, design, life, labels):
    stats = m.inspect(data, design, life, "lethal", m.Match(1))
    if labels is not None and labels != data["founders"]:
        raise ValueError("Different marked position between treatments")
    return stats


def study(
    out=OUT,
    *,
    root=m.e.FITS,
    source=m.p.SOURCE,
    seeds=SEEDS,
    device="cpu",
    design=DESIGN,
    life=m.s.LIFE,
    resume=False,
    audit=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or set(seeds) - set(SEEDS)
        or len(set(seeds)) != len(seeds)
        or sum((audit, resume, reproduce)) > 1
        or life.founders < 2
    ):
        raise ValueError("Use distinct searches, multiple founders and one mode")
    fits = {}
    for seed in seeds:
        weights, targets, hashes = m.e.controllers(seed, root, source)
        index = design.seed + SEEDS.index(seed)
        labels = None
        cells = {}
        for focal, others in PAIRS:
            start = monotonic()
            settings = {
                "seed": index,
                "policy": seed,
                "focal": focal,
                "others": others,
                "life": asdict(life),
                "arena": asdict(replace(m.p.ARENA, count=life.capacity)),
                "ground": asdict(m.p.g.GROUND),
                "cover": asdict(m.p.g.LAYER),
                "hunter": targets["short"].tolist(),
                "capture": True,
                "networks": {k: hashes[k] for k in ("both", "occluded")},
                "schedule": list(design.schedule),
                "worlds": design.worlds,
                "events": list(m.EXTRA),
                "near": m.NEAR,
                "agreement": m.AGREEMENT,
            }
            path = out / f"{focal}-{others}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                saved = load(path)
                if saved["settings"] != settings:
                    raise ValueError("Changed controller or conditions")
                data = saved["results"]
            if not reuse or reproduce:
                sim = build(
                    weights, targets["short"], focal, others, device=device, life=life
                )
                measured = m.measure(sim, design, index)
                if reproduce and measured != data:
                    raise ValueError("Family trajectories changed")
                data = measured
            stats = check(data, design, life, labels)
            labels = data["founders"]
            cells[focal, others] = stats
            if not reuse:
                save(
                    path,
                    {
                        "settings": settings,
                        "results": data,
                        "torch": str(torch.__version__),
                        "device": str(device),
                    },
                )
            print(
                seed,
                focal,
                others,
                *[f"{k}={stats[k][-1]:.5f}" for k in METRICS[:4]],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        fits[seed] = contrast(cells)
        print(
            "matched",
            seed,
            *[
                f"{k}={fits[seed]['vs_' + k + '.interaction.tag_body_ticks'][-1]:.4f}"
                for k in TYPES[1:]
            ],
            flush=True,
        )
    if set(seeds) == set(SEEDS):
        result = summarize(fits, design, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if result != load(path):
                raise ValueError("Family contrasts changed")
        else:
            save(path, result)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=m.e.FITS)
    parser.add_argument("--source", type=Path, default=m.p.SOURCE)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
