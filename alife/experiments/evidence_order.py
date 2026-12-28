"""Counterbalance the timing of evidence for two hidden contact laws."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.core import RandomStream
from alife.experiments import conflict as c
from alife.experiments import motion
from alife.experiments.archive import load, save
from alife.experiments.navigation import read
from alife.habitats.encounters import Passage

ORDERS = ("original", "first", "last", "shuffled")
DESIGNS = ("coupled", "calibrated", "variable", "material")
EXPERIENCE = 116003
BOOTSTRAP = 116017
OPPOSITE = {"fast": "slow", "slow": "fast"}


def schedule(worlds, order, seed=EXPERIENCE):
    """A and B are the two surfaces used later as probes."""
    if worlds < 1 or order not in ORDERS:
        raise ValueError("Expected an order and a positive number of worlds")
    score = RandomStream(seed, "cpu", "order").uniform(worlds, 6)
    if order == "original":
        return torch.arange(6)[None].expand(worlds, -1)
    if order == "first":
        score[:, 2:] += 1
    elif order == "last":
        score[:, :2] += 1
    return score.argsort(-1)


class Ordered(c.Conflict):
    def __init__(self, worlds, device, order, flip, *, receptor, seed=EXPERIENCE):
        super().__init__(worlds, device, receptor=receptor, seed=seed)
        self.flip = flip
        self.order = schedule(worlds, order, seed).to(device)
        if flip:
            self.speeds = {k: self.speeds[v] for k, v in OPPOSITE.items()}
        # Each branch has the same permutation of time indices in each world.
        # Leave angle and noise indexed by physical time.
        table = [super(Ordered, self).event(i, c.SIGNS[0]) for i in range(6)]
        self.trials = []
        index = torch.cat([self.order, self.order])
        rows = torch.arange(2 * worlds, device=device)[:, None]
        for values in zip(*table, strict=True):
            x = torch.stack(values, dim=1)
            self.trials.append(x[rows, index])

    def event(self, index, polarity):
        if polarity not in c.SIGNS or not 0 <= index < 6:
            raise ValueError("Unknown polarity or event")
        cue, speed, positive = [v[:, index] for v in self.trials]
        return cue, speed, positive if polarity == c.SIGNS[0] else ~positive

    def returning(self, history, stimulus):
        if self.flip:
            stimulus = replace(stimulus, speed=OPPOSITE[stimulus.speed])
        return super().returning(history, stimulus)


def names():
    for sign in c.SIGNS:
        for cue in c.TESTS:
            yield sign, cue, f"{sign}.{cue.material}.{cue.speed}"


def score(ledger, worlds):
    """Crossed tests per history plus independent effects in the full 2 x 2."""
    if set(ledger) != {k for _, _, k in names()}:
        raise ValueError("Missing probe decisions")
    axes = {}
    for sign, cue, key in names():
        contacts = torch.tensor(ledger[key], dtype=torch.float64)
        if contacts.shape != (2, worlds) or not (contacts.eq(0) | contacts.eq(1)).all():
            raise ValueError("Expected two binary contact histories")
        values = contacts.mean(1)
        m = 1 if (sign == "positive") == (cue.material == "A") else -1
        s = 1 if (sign == "positive") == (cue.speed == "fast") else -1
        for i, law in enumerate(("material", "motion")):
            for k, v in (
                ("mark", m),
                ("speed", s),
                ("crossed", m if i == 0 else s),
                ("familiar", m),
            ):
                if (
                    k == "crossed"
                    and cue.familiar
                    or k == "familiar"
                    and not cue.familiar
                ):
                    continue
                axes.setdefault(law + "_" + k, []).append(float(values[i]) * v)
    stats = {k: 2 * sum(row) / len(row) for k, row in axes.items()}
    stats["contrast"] = (stats["material_crossed"] + stats["motion_crossed"]) / 2
    stats["mark_change"] = stats["material_mark"] - stats["motion_mark"]
    return stats


@torch.inference_mode()
def trial(root, design, seed, worlds, device):
    model, meta = read(root / f"{design}-{seed}.json.gz", device)
    cfg = motion.DESIGNS[design]
    if (
        meta["seed"] != seed
        or meta["condition"] != design
        or Passage(**meta["world"]) != cfg
        or model.spec.channels != cfg.feature_width
        or meta["fit"]["batches"] != 1000
    ):
        raise ValueError("Unexpected source policy")
    archive = {}
    for name in ORDERS:
        table = []
        for flip in (False, True):
            probe = Ordered(worlds, device, name, flip, receptor=cfg)
            data = c.factorial(probe, model)
            table.append(
                {
                    key: data[sign, cue]["contact"].long().tolist()
                    for sign, cue, key in names()
                }
            )
        archive[name] = table
    return {
        "design": design,
        "seed": seed,
        "worlds": worlds,
        "test_seed": EXPERIENCE,
        "device": device,
        "torch": str(torch.__version__),
        "tests": archive,
    }


def average(rows):
    return {k: sum(row[k] for row in rows) / len(rows) for k in rows[0]}


def unpack(item, design, seed, worlds):
    if (
        (item["design"], item["seed"], item["worlds"], item["test_seed"])
        != (design, seed, worlds, EXPERIENCE)
        or set(item["tests"]) != set(ORDERS)
        or any(len(v) != 2 for v in item["tests"].values())
    ):
        raise ValueError("Missing history or orientation")
    return {
        k: average([score(v, worlds) for v in pair])
        for k, pair in item["tests"].items()
    }


def summarize(rows):
    means = {k: average([r[k] for r in rows]) for k in ORDERS}
    estimates = {}
    for k in ORDERS:
        estimates[k] = {
            label: paired_estimate([v[k][label] for v in rows], seed=BOOTSTRAP)
            for label in (
                "material_crossed",
                "motion_crossed",
                "contrast",
                "mark_change",
            )
        }
    estimates["last_minus_first"] = paired_estimate(
        [r["last"]["contrast"] - r["first"]["contrast"] for r in rows], seed=BOOTSTRAP
    )
    return {"means": means, "effects": estimates, "records": rows}


def study(root, out, device="cpu", *, resume=False, audit=False, worlds=1024):
    if audit:
        info = load(out / "summary.json")
        worlds = info["worlds"]
    clock = monotonic()
    groups = {}
    for design in DESIGNS:
        rows = []
        for seed in motion.SEEDS:
            path = out / f"{design}-{seed}.json.gz"
            if audit or (resume and path.exists()):
                item = load(path)
            else:
                item = trial(root, design, seed, worlds, device)
                save(path, item)
            row = unpack(item, design, seed, worlds)
            rows.append(row)
            print(
                design,
                seed,
                *[round(v["contrast"], 4) for v in row.values()],
                "s",
                round(monotonic() - clock, 1),
                flush=True,
            )
        groups[design] = summarize(rows)
    summary = {
        "seeds": list(motion.SEEDS),
        "worlds": worlds,
        "test_seed": EXPERIENCE,
        "permutations": {k: schedule(worlds, k).tolist() for k in ORDERS},
        "summary": groups,
    }
    if audit:
        if info != summary:
            raise ValueError("Order summary and paired contacts differ")
    else:
        save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/motion/policies"))
    p.add_argument("--out", type=Path, default=Path("runs/evidence-order"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.device,
        resume=args.resume,
        audit=args.audit,
        worlds=args.worlds,
    )
    print("Verified", len(motion.SEEDS) * len(DESIGNS), "controllers.")
