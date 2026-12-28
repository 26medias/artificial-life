"""Test the effect of selected markings in new experiences and new observers."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments.archive import load, save
from alife.experiments.navigation import SEEDS
from alife.experiments.resemblance import KINDS, TRAITS, Assay, cosine
from alife.experiments.select_resemblance import (
    DEFAULT,
    ROOT,
    check_step,
    measurements,
    observer,
    selection,
)

REPEATS = 4
SEED = 137021
BOOT = 137039
CONDITIONS = ("original", "foreign", "reset", "other", "faster")
SOURCES = ("stable", "neutral")


def prepare(cfg, archives):
    ref = torch.tensor(archives["stable"]["reference"], dtype=torch.float32)
    if ref.shape != (cfg.populations, 1, 6):
        raise ValueError("Wrong number of reference marks")
    marks = {}
    for kind, packet in archives.items():
        if packet["reference"] != archives["stable"]["reference"]:
            raise ValueError("Different selection reference")
        genes = {
            k: torch.tensor(packet["descendants"][k], dtype=torch.float32)
            for k in TRAITS
        }
        for v in genes.values():
            if v.shape != (cfg.populations, cfg.members, 6):
                raise ValueError("Missing offspring")
            torch.testing.assert_close(
                v.norm(dim=-1), torch.ones_like(v[..., 0]), rtol=0, atol=1e-6
            )
        marks[kind] = genes
    return ref, marks


def summarize_families(cfg, archives):
    reference, marks = prepare(cfg, archives)
    families = {}
    for name, genes in marks.items():
        r = archives[name]
        tag = cosine(genes, reference)
        d = {k: v.double().mean(-1).tolist() for k, v in tag.items()}
        d["history"] = r["history"]
        if r["events"]:
            d["first"] = (
                torch.tensor([row["first"] for row in r["events"]], dtype=torch.float64)
                .mean((1, 2))
                .tolist()
            )
            d["contacts"] = (
                torch.tensor([row["hit"] for row in r["events"]], dtype=torch.float64)
                .mean((1, 2))
                .tolist()
            )
            d["approach"] = (
                torch.tensor(
                    [row["approach"] for row in r["events"]], dtype=torch.float64
                )
                .mean(1)
                .tolist()
            )
        families[name] = d
    if any(
        a["first"] != b["first"]
        for a, b in zip(
            archives["stable"]["events"], archives["reset"]["events"], strict=True
        )
    ):
        raise ValueError("Private reset occurred too early")
    return families


def collect(cfg, index, brain, other, device, reference, marks):
    speeds = replace(cfg.passage(), slow=0.110, fast=0.145)
    ordinary = Assay(brain, cfg.passage(), device)
    independent = Assay(other, cfg.passage(), device)
    faster = Assay(brain, speeds, device)
    trials = {}
    for setting in CONDITIONS:
        local = reference.roll(-1, 0) if setting == "foreign" else reference
        assay = {"other": independent, "faster": faster}.get(setting, ordinary)
        trials[setting] = {}
        for name in SOURCES:
            skin = marks[name]["visible"]
            records = []
            for repeat in range(REPEATS):
                values = assay.measure(
                    SEED,
                    ("trial", str(index), str(repeat)),
                    local.expand_as(skin),
                    skin,
                    reset=setting == "reset",
                )
                records.append(measurements(values, False))
            trials[setting][name] = records
    return trials


def check(cfg, data):
    if set(data) != set(CONDITIONS):
        raise ValueError("Incomplete transfer")
    analysis = {}
    reference = data["original"]["stable"]
    for key, condition in data.items():
        if set(condition) != set(SOURCES):
            raise ValueError("Missing comparison")
        summary = {}
        for k, rows in condition.items():
            if len(rows) != REPEATS:
                raise ValueError("Wrong repetition count")
            for j, row in enumerate(rows):
                check_step(row, cfg)
                if row["first"] != condition["stable"][j]["first"] or (
                    key == "reset" and row["first"] != reference[j]["first"]
                ):
                    raise ValueError("Descendants affected a prior encounter")
            summary[k] = {}
            for field in ("first", "hit", "approach"):
                x = torch.tensor([r[field] for r in rows], dtype=torch.float64)
                if field != "approach":
                    x = x.mean(-1)
                summary[k][field] = x.mean(0).tolist()
        analysis[key] = summary
    return analysis


def evaluate(cfg, root, source, out, seed, device, *, resume, audit):
    index = SEEDS.index(seed)
    second = SEEDS[(index + 1) % len(SEEDS)]
    brain, digest = observer(root, seed, device)
    other, second_digest = observer(root, second, device)
    archives = {
        k: selection(cfg, index, k, digest, source, None, resume=False, audit=True)
        for k in KINDS
    }
    ref, marks = prepare(cfg, archives)
    provenance = {
        k: sha256((source / f"{k}-{seed}.json.gz").read_bytes()).hexdigest()
        for k in KINDS
    }
    settings = {
        "fit": seed,
        "observer": digest,
        "other": second,
        "new_observer": second_digest,
        "seed": SEED,
        "config": asdict(cfg),
        "sources": provenance,
        "repeats": REPEATS,
    }
    dest = out / f"transfer-{seed}.json.gz"
    cached = audit or (resume and dest.exists())
    if cached:
        packet = load(dest)
        if packet["settings"] != settings:
            raise ValueError("Incompatible transfer settings")
    else:
        packet = {
            "settings": settings,
            "device": str(device),
            "torch": str(torch.__version__),
            "data": collect(cfg, index, brain, other, device, ref, marks),
        }
    trials = check(cfg, packet["data"])
    families = summarize_families(cfg, archives)
    if not cached:
        save(dest, packet)
    return {"families": families, "tests": trials}


def summarize(records, seeds):
    def mean(x):
        return torch.tensor(x, dtype=torch.float64).mean(-1)

    def stats(x):
        return paired_estimate(x, seed=BOOT)

    family = {}
    for trait in TRAITS:
        scores = {k: mean([r["families"][k][trait] for r in records]) for k in KINDS}
        family[trait] = {
            k: stats(scores["stable"] - v) for k, v in scores.items() if k != "stable"
        }
    tests = {}
    for k in CONDITIONS:
        tests[k] = {}
        for field in ("first", "hit", "approach"):
            scores = {
                s: mean([r["tests"][k][s][field] for r in records]) for s in SOURCES
            }
            tests[k][field] = stats(scores["stable"] - scores["neutral"])

    def effects(key):
        return torch.tensor(tests[key]["hit"]["differences"], dtype=torch.float64)

    return {
        "seeds": list(seeds),
        "records": records,
        "selection": family,
        "transfer": tests,
        "interaction": stats(effects("original") - effects("foreign")),
    }


def study(
    root,
    source,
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
        raise ValueError("Expected distinct training fits")
    start = monotonic()
    records = []
    for seed in seeds:
        r = evaluate(cfg, root, source, out, seed, device, resume=resume, audit=audit)
        records.append(r)
        print(
            seed,
            "contact",
            *[
                round(sum(v["hit"]) / cfg.populations, 5)
                for v in r["tests"]["original"].values()
            ],
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    if partial:
        return
    summary = summarize(records, seeds)
    path = out / "summary.json"
    if audit:
        if summary != load(path):
            raise ValueError("Selection or transfer summary mismatch")
    else:
        save(path, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=Path("runs/resemblance/selection"))
    p.add_argument("--out", type=Path, default=Path("runs/resemblance/evaluation"))
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--partial", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
