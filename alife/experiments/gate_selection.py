"""Natural selection on expression of a trained regulator in a shared field."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import cohorts
from alife.analysis.estimates import paired_estimate
from alife.core import Controller, Genome, Trait
from alife.experiments import consolidation as training
from alife.experiments import learning_ecology as ecology
from alife.experiments.archive import load, save
from alife.experiments.motor_learning import GROUP

SEEDS = dict(
    zip(
        training.SEEDS,
        (121021, 121037, 121049, 121057, 121073, 121087, 121093, 121109),
        strict=True,
    )
)
BOOT = 121133
LOCI = ("expression",)
ASSIGN = ("first", "second")
BASELINES = (0.99, 0.997)
HAZARDS = {"stable": 0.0, "changing": 1 / 128}
RULES = ("ordinary", "accounted")
BASE = ecology.Community(worlds=128, ticks=1536, mutation=0)


class Expression(Genome):
    """Place an allele in all, none or one of two random halves of the founders."""

    def __init__(self, assignment):
        if assignment not in (*ASSIGN, "all", "none"):
            raise ValueError("Unknown allocation of founders")
        super().__init__(expression=Trait(0.5, low=0, high=1))
        self.assignment = assignment

    def count(self, slots):
        if self.assignment in ASSIGN and slots % 2:
            raise ValueError("Reciprocal assignment needs equal halves")
        return (
            slots // 2
            if self.assignment in ASSIGN
            else slots * int(self.assignment == "all")
        )

    def founders(self, layout, rng):
        rank = rng.fork("expression").uniform(*layout.shape).argsort(-1)
        present = rank < self.count(layout.slots)
        if self.assignment == "second":
            present = ~present
        return {"expression": present.to(layout.dtype)}


class RegulatedPopulation(Controller):
    """The gene influences behavior only through the retention readout."""

    def __init__(self, brain, constant, *, silent=False):
        super().__init__()
        self.brain = brain
        self.constant = constant
        self.silent = silent

    def initial(self, layout, genes):
        return self.brain.initial(layout, {})

    def forward(self, obs, memory, genes, rng):
        energy = obs["energy"]
        enabled = genes["expression"] > 0
        if self.silent:
            enabled = torch.zeros_like(enabled)
        return self.brain.step(
            obs,
            memory,
            rng.uniform(*energy.shape, dtype=energy.dtype),
            override=torch.full_like(energy, self.constant),
            override_mask=~enabled,
        )


@dataclass(frozen=True)
class Case:
    hazard: str
    rule: str
    assignment: str
    kind: str = "leaky"
    constant: float = 0.99

    def __post_init__(self):
        if (
            self.hazard not in HAZARDS
            or self.rule not in RULES
            or self.constant not in BASELINES
        ):
            raise ValueError("Unrecognized environment or baseline")

    @property
    def name(self):
        return (
            f"{self.kind}-{self.constant:g}-{self.hazard}-{self.rule}-{self.assignment}"
        )


def settings():
    for hazard in HAZARDS:
        for rule in RULES:
            for assignment in ASSIGN:
                for baseline in BASELINES:
                    yield Case(hazard, rule, assignment, constant=baseline)
                yield Case(hazard, rule, assignment, kind="direct")
            for assignment in ("all", "none"):
                yield Case(hazard, rule, assignment)


def build(cfg, case, brain, *, silent=False, debug=False):
    if cfg.mutation:
        raise ValueError("Keep expression fixed during transmission")
    sim = ecology.build(
        cfg,
        HAZARDS[case.hazard],
        allocation=case.rule == "accounted",
        genome=Expression(case.assignment),
        debug=debug,
    )
    sim.groups[GROUP].controller = RegulatedPopulation(
        brain, case.constant, silent=silent
    )
    return sim


def follow(cfg, case, brain, device, *, silent=False):
    sim = build(cfg, case, brain, silent=silent).to(device)
    return cohorts.follow(
        sim,
        GROUP,
        LOCI,
        worlds=cfg.worlds,
        seed=cfg.seed,
        ticks=cfg.ticks,
        interval=ecology.INTERVAL,
    )


def verify(raw, cfg, case):
    count = Expression(case.assignment).count(cfg.slots)
    census = cohorts.verify(
        raw,
        worlds=cfg.worlds,
        slots=cfg.slots,
        ticks=cfg.ticks,
        interval=ecology.INTERVAL,
        low=[0],
        high=[1],
        initial=[count],
    )
    if not census.genes.eq(census.genes.round()).all() or census.change[..., 2].any():
        raise ValueError("Invalid transmission of a binary trait")
    previous = None
    for row in raw["history"]:
        size = torch.tensor(row["size"])
        n = torch.tensor(row["traits"], dtype=torch.float64).squeeze(-1)
        if (
            not n.eq(n.round()).all()
            or (count == 0 and n.any())
            or (count == cfg.slots and not n.eq(size).all())
        ):
            raise ValueError("Invalid expression count")
        if previous is not None:
            old, carriers = previous
            if ((carriers == 0) & (n > 0)).any() or (
                (carriers == old) & (n < size)
            ).any():
                raise ValueError("A lost allele reappeared")
        previous = size, n
    # Unlike archived last-cohort means, these counts include actual extinctions.
    result = census.summary(LOCI)
    result.update(
        active=float(n.mean()),
        constant=float((size - n).mean()),
        margin=float((2 * n - size).mean()),
        lost=float(n.eq(0).double().mean()),
        fixed=float(((n == size) & (n > 0)).double().mean()),
    )
    return result


def assays(root, out, seed, device, *, resume=False, audit=False):
    models = {
        k: training.read(
            root / f"{k}-{seed}.json.gz", device, expected=(k, seed, training.Fit())
        )
        for k in ("leaky", "direct")
    }
    cfg = replace(BASE, seed=SEEDS[seed])
    stats = {}
    start = monotonic()
    for case in settings():
        brain, source = models[case.kind]
        path = out / str(seed) / (case.name + ".json.gz")
        cached = audit or (resume and path.exists())
        meta = {"case": asdict(case), "life": asdict(cfg), "source": source}
        if cached:
            raw = load(path)
            if raw["settings"] != meta:
                raise ValueError("Different controller or population specification")
        else:
            raw = {
                "settings": meta,
                "torch": str(torch.__version__),
                "device": str(device),
                **follow(cfg, case, brain, device),
            }
        stat = verify(raw, cfg, case)
        if not cached:
            save(path, raw)
        stats[case.name] = stat
        if not audit:
            print(
                seed,
                case.name,
                *[round(stat[k], 4) for k in ("margin", "survival", "births")],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    return {"seed": seed, "cases": stats}


def contrast(row):
    cases = row["cases"]
    result = {}
    for hazard in HAZARDS:
        for rule in RULES:
            key = f"{hazard}-{rule}"

            for k in ("survival", "births", "generation", "time", "count"):
                a, b = [cases[Case(hazard, rule, x).name][k] for x in ("all", "none")]
                if a is not None and b is not None:
                    result[f"{key}-pure-{k}"] = a - b
            for kind, level in (("leaky", 0.99), ("direct", 0.99), ("leaky", 0.997)):
                items = [cases[Case(hazard, rule, a, kind, level).name] for a in ASSIGN]
                result[f"{key}-{kind}-{level:g}"] = sum(r["margin"] for r in items) / 2
            result[key + "-leaky-minus-direct"] = (
                result[key + "-leaky-0.99"] - result[key + "-direct-0.99"]
            )
        result[hazard + "-accounting"] = (
            result[hazard + "-accounted-leaky-0.99"]
            - result[hazard + "-ordinary-leaky-0.99"]
        )
    for rule in RULES:
        result[rule + "-hazard"] = (
            result[f"changing-{rule}-leaky-0.99"] - result[f"stable-{rule}-leaky-0.99"]
        )
    return result


def study(root, out, device, *, seeds=training.SEEDS, resume=False, audit=False):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use independent fit identifiers")
    rows = [
        assays(root, out, seed, device, resume=resume, audit=audit) for seed in seeds
    ]
    effects = [contrast(row) for row in rows]
    keys = sorted(set.intersection(*(set(row) for row in effects)))
    summary = {
        "records": rows,
        "effects": {
            k: paired_estimate([r[k] for r in effects], seed=BOOT) for k in keys
        },
    }
    path = out / "summary.json"
    if audit:
        if summary != load(path):
            raise ValueError("Summary differs from the population records")
    else:
        save(path, summary)
    print("Verified", len(rows) * len(list(settings())) * BASE.worlds, "populations.")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/consolidation"))
    p.add_argument("--out", type=Path, default=Path("runs/gate-selection"))
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=SEEDS, default=training.SEEDS
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.device,
        seeds=args.seeds,
        resume=args.resume,
        audit=args.audit,
    )
