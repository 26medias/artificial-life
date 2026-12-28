"""Calibrate two-reserve reproduction without selecting on a genetic outcome."""

from __future__ import annotations

import argparse
import hashlib
import statistics
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.core import Genome, Trait
from alife.experiments import hunger as h
from alife.experiments.archive import load, save
from alife.experiments.roaming import ROOT
from alife.habitats.brood import Brood, build
from alife.learning.segments import rollout
from alife.neural.motor_history import HistoryRule, Practice

OUT = Path("runs/brood/calibration")
FIT = h.SEEDS[:2]
MODES = ("immediate", "latent")
BODIES = ("anchor", "stride", "flow")
THRESHOLDS = (10, 8, 6)
GROUP = "bodies"
RULE = HistoryRule()
BLOCK = 32
TRAITS = ("plasticity", "marker")


@dataclass(frozen=True)
class Design:
    worlds: int = 32
    first: int = 193001
    ticks: tuple[int, ...] = (64, 128, 256, 512)

    def __post_init__(self):
        if (
            not self.ticks
            or any(
                type(x) is not int or x < 1
                for x in (self.worlds, self.first, *self.ticks)
            )
            or tuple(sorted(set(self.ticks))) != self.ticks
        ):
            raise ValueError("Use positive batches and increasing checkpoints")


PILOT = Design()
LIFE = Brood()


def genes(mutation):
    locus = Trait(0.0, mutation=mutation, low=-1.5, high=1.5)
    return Genome(**dict.fromkeys(TRAITS, locus))


def engine(
    model,
    body,
    life,
    *,
    mutation=0.15,
    express=True,
    late=False,
    debug=False,
    genome=None,
    regrowth=0.25,
):
    if body not in BODIES:
        raise ValueError("Unknown motion or supply")
    policy = Practice(
        model, (12.0, 12.0), RULE, learn=express, late=late, gain_gene=TRAITS[0]
    )
    return build(
        policy,
        genes(mutation) if genome is None else genome,
        life,
        anchored=body != "stride",
        regrowth=regrowth,
        stock_shift=(1, 0) if body == "flow" else (),
        debug=debug,
    )


def counts(before, step):
    record = step.records[GROUP]
    pop = before.groups[GROUP]
    after = step.state.groups[GROUP]
    births = record.newborn.sum(1)
    died = record.died.sum(1)
    expired = record.events["expired"]
    empty, hurt = (record.events["after"] <= 0).unbind(-1)
    metabolic = pop.alive & (empty | hurt)
    bad = (
        (births != record.reproduced.sum(1))
        | (after.size != pop.size + births - died)
        | ((pop.size == 0) & (after.size != 0))
        | (record.reproduced & ~record.events["eligible"]).any(1)
        | (record.died != (expired | metabolic)).any(1)
        | (expired & metabolic).any(1)
        | (after.body["paid"] != record.reproduced).any(1)
    )
    return births, died, bad


def pilot_measure(before, step):
    births, died, invalid = counts(before, step)
    after = step.state.groups[GROUP]
    for k in TRAITS:
        invalid |= (after.genes[k] != 0).any(1)
    invalid |= (after.memory["sensitivity"] != 0).any((1, 2))
    return torch.stack((births, died, invalid.long()), -1)


@torch.inference_mode()
def calibration(sim, seed, design=PILOT, *, block=BLOCK, capture=0):
    state = sim.start(design.worlds, seed=seed)
    seen = []
    for final, totals in rollout(
        sim, state, design.ticks, pilot_measure, block=block, capture=capture
    ):
        seen.append(torch.cat((final.groups[GROUP].size[:, None], totals), -1))
    size, births, deaths, bad = torch.stack(seen).long().cpu().unbind(-1)
    if bad.any():
        raise ValueError("Invalid population or change in the unexpressed control")
    return {"size": size.tolist(), "births": births.tolist(), "deaths": deaths.tolist()}


def inspect(row, life, design=PILOT):
    if set(row) != {"births", "deaths", "size"}:
        raise ValueError("Missing census")
    size, births, deaths = [torch.tensor(row[k]) for k in ("size", "births", "deaths")]
    limit = torch.tensor(design.ticks)[:, None] * life.slots
    if (
        any(
            x.dtype != torch.long
            or x.shape != (len(design.ticks), design.worlds)
            or (x < 0).any()
            for x in (size, births, deaths)
        )
        or not torch.equal(size, births + life.founders - deaths)
        or (size > life.slots).any()
        or (births > limit).any()
        or (deaths > limit).any()
        or any(
            (x.diff(dim=0) < 0).any() or x.diff(dim=0)[size[:-1] == 0].any()
            for x in (births, deaths)
        )
    ):
        raise ValueError("Population totals disagree")
    return size[-1].gt(0).tolist(), births[-1].tolist()


def name(fit, mode, body, threshold):
    return f"{fit}.{mode}.{body}.{threshold}"


def choose(data, life=LIFE, design=PILOT):
    results = {}
    chosen = None
    for threshold in THRESHOLDS:
        viable = True
        for mode in MODES:
            for body in BODIES:
                live, counts = [], []
                for fit in FIT:
                    active, births = inspect(
                        data[name(fit, mode, body, threshold)], life, design
                    )
                    live.extend(active)
                    counts.extend(births)
                median = statistics.median(counts)
                results[f"{mode}.{body}.{threshold}"] = {
                    "occupied": sum(live),
                    "median": median,
                }
                if mode == "immediate":
                    viable &= sum(live) * 2 >= len(live) and median >= 2 * life.founders
        if viable and chosen is None:
            chosen = threshold
    if len(data) != len(results) * len(FIT):
        raise ValueError("Unexpected calibration cases")
    return {"chosen": chosen, "endpoints": results}


def settings(fit, mode, root, life, design, block):
    return {
        "source": hashlib.sha256(
            (root / f"{mode}-{fit}.json.gz").read_bytes()
        ).hexdigest(),
        "mode": mode,
        "fit": fit,
        "life": asdict(life),
        "rule": asdict(RULE),
        "ticks": list(design.ticks),
        "worlds": design.worlds,
        "seed": design.first + FIT.index(fit),
        "mutation": 0.0,
        "bodies": list(BODIES),
        "thresholds": list(THRESHOLDS),
        "block": block,
    }


def study(
    out=OUT,
    *,
    root=ROOT,
    device="cpu",
    capture=0,
    block=BLOCK,
    life=LIFE,
    design=PILOT,
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((audit, resume, reproduce)) > 1:
        raise ValueError("Use one archive operation")
    all_rows = {}
    for fit in FIT:
        for mode in MODES:
            model = h.read(root, mode, fit)
            cfg = settings(fit, mode, root, life, design, block)
            path = out / f"{mode}-{fit}.json.gz"
            use = audit or reproduce or (resume and path.exists())
            if use:
                archive = load(path)
                if archive["settings"] != cfg:
                    raise ValueError("Different calibration settings or source")
                rows = archive["records"]
            if not use or reproduce:
                current = {}
                for body in BODIES:
                    for threshold in THRESHOLDS:
                        t = monotonic()
                        sim = engine(
                            model,
                            body,
                            replace(life, threshold=threshold),
                            mutation=0.0,
                        ).to(device)
                        key = name(fit, mode, body, threshold)
                        value = calibration(
                            sim, cfg["seed"], design, block=block, capture=capture
                        )
                        if reproduce and value != rows[key]:
                            raise ValueError("Changed reproductive events")
                        live, births = inspect(value, life, design)
                        print(
                            key,
                            "occupied",
                            sum(live),
                            "median",
                            statistics.median(births),
                            "seconds",
                            round(monotonic() - t, 1),
                            flush=True,
                        )
                        current[key] = value
                rows = current
            if set(rows) != {name(fit, mode, b, t) for b in BODIES for t in THRESHOLDS}:
                raise ValueError("Incomplete calibration data")
            if not use:
                save(
                    path,
                    {
                        "settings": cfg,
                        "records": rows,
                        "device": str(device),
                        "torch": str(torch.__version__),
                    },
                )
            all_rows.update(rows)
    summary = choose(all_rows, life, design)
    path = out / "summary.json"
    if audit or reproduce:
        if load(path) != summary:
            raise ValueError("Changed calibration choice")
    else:
        save(path, summary)
    print("chosen", summary["chosen"], flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    group = parser.add_mutually_exclusive_group()
    for flag in ("audit", "resume", "reproduce"):
        group.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
