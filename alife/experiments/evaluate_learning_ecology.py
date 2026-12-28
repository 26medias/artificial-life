"""Compete descendants of two learning environments in fresh matched populations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import cohorts
from alife.analysis.estimates import paired_estimate
from alife.core import FounderGenome, Genome, RandomStream, Trait
from alife.experiments import learning_ecology as exp
from alife.experiments.archive import load, save

TRAITS = (*exp.LOCI, "origin")
DRAW = 117073
TRIAL = 117089
BOOT = 117101
HAZARDS = {"stable": 0, "changing": 128}


def sources(root, base):
    data = {}
    for case in exp.settings():
        packet = load(root / (case.name + ".json.gz"))
        data[case] = exp.audit(packet, case, replace(base, basal=case.basal))
    return data


def assign(banks, slots, reverse):
    """Swap source assignments without changing the draw or physical context."""
    if slots % 2:
        raise ValueError("Use equal founder counts")
    founders = []
    for i, (key, gap) in enumerate(HAZARDS.items()):
        block = banks[exp.Condition(gap)]
        draws = RandomStream(DRAW, "cpu", key).uniform(len(block.size), slots // 2)
        genes = cohorts.sample(block.live, block.genes, draws).float()
        founders.append(torch.cat([genes, torch.full_like(genes[..., :1], i)], -1))
    return torch.cat(founders[::-1] if reverse else founders, 1)


def controls(cfg, genes, case, reverse):
    return {
        "ecology": asdict(cfg),
        "condition": asdict(case),
        "reversed": reverse,
        "draw": DRAW,
        "founders": genes.tolist(),
    }


def compete(cfg, genes, case, device, reverse):
    if cfg.mutation != 0:
        raise ValueError("Competition preserves founder genomes")
    fixed = Genome(**exp.Timescales(0).traits, origin=Trait(0.5, low=0, high=1))
    genome = FounderGenome(fixed, {k: genes[..., i] for i, k in enumerate(TRAITS)})
    sim = exp.build(cfg, case.risk, express=case.express, genome=genome).to(device)
    return {
        **controls(cfg, genes, case, reverse),
        "device": str(device),
        "torch": str(torch.__version__),
        **cohorts.follow(
            sim,
            exp.GROUP,
            TRAITS,
            worlds=cfg.worlds,
            seed=cfg.seed,
            ticks=cfg.ticks,
            interval=exp.INTERVAL,
        ),
    }


def verify(data, cfg, genes, case, reverse):
    for k, value in controls(cfg, genes, case, reverse).items():
        if data[k] != value:
            raise ValueError("Mismatched test environment or ancestors")
    result = cohorts.verify(
        data,
        worlds=cfg.worlds,
        slots=cfg.slots,
        ticks=cfg.ticks,
        interval=exp.INTERVAL,
        initial=genes.double().sum(1),
        low=[exp.LOW, exp.LOW, 0],
        high=[exp.HIGH, exp.HIGH, 1],
    )
    if result.change[..., 2].abs().max() > 1e-10:
        raise ValueError("Unexpected transmission error")
    match = (result.genes[:, :, None] == genes[:, None]).all(-1)
    if (result.live & ~match.any(-1)).any():
        raise ValueError("A descendant carried an unassigned genotype")
    for row in data["history"]:
        count = torch.tensor(row["traits"], dtype=torch.float64)[:, -1]
        if not count.eq(count.round()).all():
            raise ValueError("Invalid number of living descendants")
    # Use actual occupancy at the endpoint. Archived survivors of extinct
    # worlds are useful for analysis of the past, but cannot score here.
    margin = (2 * count - result.size) / cfg.slots
    return result, margin


def estimate(vector):
    return paired_estimate(vector, seed=BOOT)


def comparisons(banks):
    def delta(cost=0.020, *, express=True, allocation=False, locus=0):
        def value(gap):
            return banks[exp.Condition(gap, cost, express, allocation)].average[
                :, locus
            ]

        return value(128) - value(0)

    result = {}
    for k, cost in (("low", 0.020), ("high", 0.025)):
        active = delta(cost)
        silent = delta(cost, express=False)
        result[k] = {
            "changing_minus_stable": estimate(active),
            "marker": estimate(delta(cost, locus=1)),
            "silent": estimate(silent),
            "minus_silent": estimate(active - silent),
        }
    result["allocation"] = {
        "changing_minus_stable": estimate(delta(allocation=True)),
        "minus_ordinary": estimate(delta(allocation=True) - delta()),
    }
    for label, gap in HAZARDS.items():
        sensed = banks[exp.Condition(gap, allocation=True)]
        ordinary = banks[exp.Condition(gap)]
        result["allocation"][label] = {
            k: estimate(getattr(sensed, k).double() - getattr(ordinary, k).double())
            for k in ("survived", "births", "size")
        }
    return result


def contrast(scores, mask):
    if not mask.any():
        return None
    a, b = [scores[key][mask] for key in HAZARDS]
    return {
        "worlds": int(mask.sum()),
        "stable": estimate(a),
        "changing": estimate(b),
        "interaction": estimate(b - a),
    }


def study(root, out, device, *, resume=False, audit=False, base=None, horizon=1536):
    start = monotonic()
    if base is None:
        base = exp.Community()
    banks = sources(root, base)
    stable, changing = [banks[exp.Condition(gap)] for gap in HAZARDS.values()]
    paired = stable.survived & changing.survived
    summary = {
        "populations": {k.name: v.summary(exp.LOCI) for k, v in banks.items()},
        "origins": comparisons(banks),
        "surviving_pairs": paired.tolist(),
        "competition": {},
    }
    cfg = replace(base, mutation=0, seed=TRIAL, basal=0.020, ticks=horizon)
    for expressed in (True, False):
        trials, scores = {}, {}
        for name, gap in HAZARDS.items():
            case = exp.Condition(gap, express=expressed)
            results, margins = [], []
            for reverse in (False, True):
                genes = assign(banks, cfg.slots, reverse)
                path = out / f"{case.name}-{int(reverse)}.json.gz"
                cached = audit or (resume and path.exists())
                data = (
                    load(path) if cached else compete(cfg, genes, case, device, reverse)
                )
                census, score = verify(data, cfg, genes, case, reverse)
                if not cached:
                    save(path, data)
                results.append(census.summary(TRAITS))
                margins.append(score)
                print(
                    case.name,
                    int(reverse),
                    round(float(score.mean()), 5),
                    "seconds",
                    round(monotonic() - start, 1),
                    flush=True,
                )
            scores[name] = torch.stack(margins).mean(0)
            if not expressed and scores[name].any():
                raise ValueError("Unexpressed origins should exactly cancel")
            trials[name] = results
        summary["competition"]["active" if expressed else "silent"] = {
            "orders": trials,
            "all": contrast(scores, torch.ones_like(paired)),
            "survivors": contrast(scores, paired),
        }
    path = out / "summary.json"
    if audit:
        if load(path) != summary:
            raise ValueError("Summary differs from census records")
    else:
        save(path, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("runs/learning-ecology"))
    p.add_argument("--out", type=Path, default=Path("runs/learning-competition"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    summary = study(
        args.root, args.out, args.device, resume=args.resume, audit=args.audit
    )
    print(
        "Verified",
        len(summary["populations"]),
        "population conditions and both competitions.",
    )
