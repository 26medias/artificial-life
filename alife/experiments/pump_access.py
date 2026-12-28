"""Selection on the ability to exchange energy in a population of private learners."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import cohorts
from alife.analysis.estimates import paired_estimate
from alife.core import Engine, Genome, Organism, Trait
from alife.experiments.archive import load, save
from alife.experiments.exchange_learning import GROUP, Ecology, JointLearner
from alife.habitats.basin import Membrane, OpenField, Surroundings
from alife.habitats.resource import Budget

LOCI = ("pump",)
MIXED = ("first", "second")
ASSIGNMENTS = (*MIXED, "all", "none", "rare", "common")


@dataclass(frozen=True)
class Community:
    worlds: int = 256
    slots: int = 8
    seed: int = 127043
    ticks: int = 2048
    interval: int = 128
    lifetime: int = 512
    jitter: int = 128
    initial: float = 1.8
    limit: float = 4.0
    transfer: float = 1.8
    threshold: float = 3.6
    mature: int = 48

    def __post_init__(self):
        if (
            min(self.worlds, self.slots, self.ticks, self.interval) < 1
            or self.slots % 2
            or not 0 <= self.jitter < self.lifetime
        ):
            raise ValueError("Need an even number of founders and positive lifetimes")

    def budget(self):
        return Budget(
            founder_energy=self.initial,
            capacity=self.limit,
            transfer=self.transfer,
            birth_at=self.threshold,
            mature=self.mature,
            lifespan=self.lifetime,
        )


class Capability(Genome):
    def __init__(self, assignment):
        if assignment not in ASSIGNMENTS:
            raise ValueError("Unknown founder allocation")
        super().__init__(pump=Trait(0.5, low=0, high=1))
        self.assignment = assignment

    def count(self, slots):
        return {
            "first": slots // 2,
            "second": slots // 2,
            "all": slots,
            "none": 0,
            "rare": 1,
            "common": slots - 1,
        }[self.assignment]

    def founders(self, layout, rng):
        ranks = rng.fork("access").uniform(*layout.shape).argsort(-1)
        if self.assignment in ("second", "common"):
            carriers = ranks >= layout.slots - self.count(layout.slots)
        else:
            carriers = ranks < self.count(layout.slots)
        return {"pump": carriers.to(layout.dtype)}


class Development(Membrane):
    """Only the organ's physical output and its operating cost depend on the gene."""

    def __init__(self, cfg, env, field, *, silent):
        super().__init__(field, env.body(), material=[1.0], trace=[env.trail])
        self.jitter = cfg.jitter
        self.silent = silent

    def develop(self, layout, placement, genes, rng):
        b = super().develop(layout, placement, genes, rng)
        q = rng.fork("lifespan").uniform(*layout.shape)
        length = (
            self.cfg.budget.lifespan + (q * (2 * self.jitter + 1)).long() - self.jitter
        )
        return {**b, "lifespan": length}

    def forward(self, body, actions, genes, rng):
        strength = genes["pump"]
        if self.silent:
            strength = torch.zeros_like(strength)
        return super().forward(
            body, {**actions, "pump": actions["pump"] * strength}, genes, rng
        )


class MovementOnly(JointLearner):
    """A control in which movements can be learned but pump logits remain zero."""

    def features(self, obs):
        choices, critic = super().features(obs)
        choices["pump"] = torch.zeros_like(choices["pump"])
        return choices, critic


def build(cfg, env, assignment, *, movement_only=False, silent=False, debug=False):
    field = replace(env.field(), budget=cfg.budget())
    habitat = OpenField(field, {GROUP: cfg.slots})
    habitat.grid = replace(habitat.grid, ordered_deposits=True)
    organism = Organism(
        cfg.slots,
        Surroundings(field, env.senses()),
        MovementOnly() if movement_only else JointLearner(),
        Development(cfg, env, field, silent=silent),
        Capability(assignment),
    )
    return Engine(habitat, {GROUP: organism}, debug=debug)


def follow(cfg, env, assignment, device, **options):
    sim = build(cfg, env, assignment, **options).to(device)
    observer = AgeTotals(device)
    history = cohorts.follow(
        sim,
        GROUP,
        LOCI,
        worlds=cfg.worlds,
        seed=cfg.seed,
        ticks=cfg.ticks,
        interval=cfg.interval,
        observe=observer,
    )
    return {**history, "exposure": observer.data.tolist()}


EXPENSES = (0.013, 0.016)
PRICES = (0.002, 0.004, 0.006)
BOOT = 127063
MEASURES = (
    "ticks",
    "birth",
    "death",
    "move",
    "hit",
    "take",
    "give",
    "stock",
    "spent",
    "earned",
    "paid",
    "extract",
    "offer",
    "injury",
    "expense",
    "lost",
)
BANDS = ("0-127", "128-255", "256+")


class AgeTotals:
    """Count the old occupants' events, including their final decisions."""

    def __init__(self, device):
        self.data = torch.zeros(
            (len(BANDS) * 2, len(MEASURES)), device=device, dtype=torch.float64
        )
        self.groups = torch.arange(len(BANDS) * 2, device=device)

    def __call__(self, before, record, after):
        age = before.age.div(128, rounding_mode="floor").clamp(max=2)
        group = age * 2 + before.genes["pump"].long()
        members = (group[..., None] == self.groups) & before.alive[..., None]
        e = record.events
        u = record.intents
        fields = torch.stack(
            [
                before.alive,
                record.reproduced,
                record.died,
                u["effort"],
                e["contacts"] > 0,
                u["extract"] > 0,
                u["offer"] > 0,
                e["food"],
                e["spent"],
                e["earned"],
                e["paid"],
                e["extracted"],
                e["offered"],
                e["injury"],
                e["cost"],
                e["lost"],
            ],
            -1,
        )
        self.data += members.flatten(0, 1).double().T @ fields.flatten(0, 1).double()


@dataclass(frozen=True)
class Condition:
    basal: float
    price: float
    allocation: str
    rule: str = "joint"

    def __post_init__(self):
        if (
            self.basal not in EXPENSES
            or self.price not in PRICES
            or self.rule not in ("joint", "uniform", "silent")
            or self.allocation not in ASSIGNMENTS
        ):
            raise ValueError("Unknown treatment")

    @property
    def label(self):
        return f"{self.basal:g}-{self.price:g}-{self.rule}-{self.allocation}"


def settings():
    for basal in EXPENSES:
        for allocation in MIXED:
            yield Condition(basal, PRICES[-1], allocation, "silent")
        for price in PRICES:
            for allocation in ASSIGNMENTS:
                yield Condition(basal, price, allocation)
            for allocation in MIXED:
                yield Condition(basal, price, allocation, "uniform")


def exposure(data, case, cfg, census):
    x = torch.tensor(data, dtype=torch.float64)
    if x.shape != (6, len(MEASURES)) or (x < 0).any() or not x.isfinite().all():
        raise ValueError("Invalid cohort observables")
    r = dict(zip(MEASURES, x.unbind(1), strict=True))
    if (
        r["birth"].sum() != census.births.sum()
        or r["death"].sum() != census.deaths.sum()
        or r["ticks"].sum() > cfg.slots * cfg.worlds * cfg.ticks
        or (r["ticks"] < (r["take"] + r["give"])).any()
        or (r["hit"] > r["ticks"]).any()
    ):
        raise ValueError("Exposure or lineage counts disagree")
    volume = Ecology().flux
    for k, command in (("extract", "take"), ("offer", "give")):
        if (
            r[command][::2].any()
            or (case.rule == "silent" and r[command].any())
            or (r[k] > (volume + 1e-7) * r[command]).any()
        ):
            raise ValueError("Unauthorized or excessive pump transfer")

    def agree(a, b):
        if not torch.allclose(a, b, rtol=2e-6, atol=1e-6):
            raise ValueError("Incorrect energy accounting")

    agree(r["paid"], r["offer"] + r["injury"])
    agree(r["injury"].sum(), r["extract"].sum())
    agree(r["earned"].sum(), r["paid"].sum() * Ecology().efficiency)
    agree(
        r["expense"],
        case.basal * r["ticks"]
        + Ecology().work * r["move"]
        + case.price * (r["take"] + r["give"]),
    )
    if (r["spent"] > r["expense"] + 1e-5).any():
        raise ValueError("Paid more than the expense")
    return x


def check(cfg, case, data):
    n = Capability(case.allocation).count(cfg.slots)
    cohort = cohorts.verify(
        data,
        worlds=cfg.worlds,
        slots=cfg.slots,
        ticks=cfg.ticks,
        interval=cfg.interval,
        low=[0],
        high=[1],
        initial=[n],
    )
    if not cohort.genes.eq(cohort.genes.round()).all() or cohort.change[..., 2].any():
        raise ValueError("Non-binary trait or transmission error")
    previous = None
    for row in data["history"]:
        size = torch.tensor(row["size"])
        pumps = torch.tensor(row["traits"], dtype=torch.float64).squeeze(-1)
        if not pumps.eq(pumps.round()).all():
            raise ValueError("Fractional trait count")
        if previous is not None:
            was, carriers = previous
            if ((carriers == 0) & (pumps > 0)).any() or (
                (carriers == was) & (pumps < size)
            ).any():
                raise ValueError("A lost allele reappeared")
        previous = size, pumps
    totals = exposure(data["exposure"], case, cfg, cohort)
    births = totals[1::2, MEASURES.index("birth")].sum()
    deaths = totals[1::2, MEASURES.index("death")].sum()
    if n * cfg.worlds + births - deaths != pumps.sum():
        raise ValueError("Carrier births and deaths disagree with final counts")
    return cohort, pumps, totals


def assay(cfg, case, device):
    env = Ecology(basal=case.basal, cost=case.price)
    return follow(
        cfg,
        env,
        case.allocation,
        device,
        movement_only=case.rule == "uniform",
        silent=case.rule == "silent",
    )


def collect(root, device, *, cfg=Community(), resume=False, audit=False):
    start = monotonic()
    results = {}
    for case in settings():
        path = root / (case.label + ".json.gz")
        meta = {
            "community": asdict(cfg),
            "treatment": asdict(case),
            "body": asdict(Ecology(basal=case.basal, cost=case.price)),
            "measures": list(MEASURES),
            "bands": list(BANDS),
        }
        cached = audit or (resume and path.exists())
        packet = (
            load(path)
            if cached
            else {
                "settings": meta,
                "device": str(device),
                "torch": str(torch.__version__),
                "population": assay(cfg, case, device),
            }
        )
        if packet["settings"] != meta:
            raise ValueError("Wrong population, body or price")
        raw = packet["population"]
        results[case] = check(cfg, case, raw)
        if not cached:
            save(path, packet)
        if not audit:
            cohort, n, _ = results[case]
            print(
                case.label,
                round(float((2 * n - cohort.size).mean()), 4),
                round(float(cohort.survived.double().mean()), 4),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    return results


def age_groups(totals):
    table = []
    for i, band in enumerate(BANDS):
        row = {}
        for j, name in enumerate(("absent", "present")):
            x = totals[i * 2 + j]
            observations = float(x[0])
            row[name] = {"ticks": int(observations)}
            if observations:
                rates = {
                    k: float(v / observations)
                    for k, v in zip(MEASURES[1:], x[1:], strict=True)
                }
                rates["net"] = (
                    rates["stock"] + rates["earned"] - rates["paid"] - rates["spent"]
                )
                row[name].update(rates)
        table.append({"age": band, **row})
    return table


def describe(result):
    population, carriers, _ = result
    alive = population.size
    other = alive - carriers
    return {
        **population.summary(LOCI),
        "carriers": float(carriers.mean()),
        "noncarriers": float(other.mean()),
        "only_carriers": int(((carriers > 0) & (other == 0)).sum()),
        "only_noncarriers": int(((other > 0) & (carriers == 0)).sum()),
        "coexist": int(((other > 0) & (carriers > 0)).sum()),
        "extinct": int((alive == 0).sum()),
        "carrier_survival": int((carriers > 0).sum()),
        "noncarrier_survival": int((other > 0).sum()),
    }


def margin(result):
    census, n, _ = result
    return 2 * n - census.size


def summarize(results):
    if set(results) != set(settings()):
        raise ValueError("Incomplete competition comparisons")
    summaries = {c.label: describe(item) for c, item in results.items()}
    differences = {}
    ages = {}
    for basal in EXPENSES:
        null_a, null_b = [
            results[Condition(basal, PRICES[-1], q, "silent")] for q in MIXED
        ]
        if not torch.equal(margin(null_a), -margin(null_b)):
            raise ValueError("Silent founder allocations did not cancel")
        for name in ("size", "births", "deaths", "day", "generation"):
            if not torch.equal(getattr(null_a[0], name), getattr(null_b[0], name)):
                raise ValueError("Unexpressed alleles changed demographics")
        for price in PRICES:
            key = f"{basal:g}-{price:g}"
            for rule in ("joint", "uniform"):
                pairs = [
                    results[Condition(basal, price, assignment, rule)]
                    for assignment in MIXED
                ]
                differences[f"{key}-{rule}"] = (margin(pairs[0]) + margin(pairs[1])) / 2
                ages[f"{key}-{rule}"] = age_groups(pairs[0][2] + pairs[1][2])
            differences[f"{key}-learning"] = (
                differences[f"{key}-joint"] - differences[f"{key}-uniform"]
            )
            all_on, all_off = [
                results[Condition(basal, price, a)][0] for a in ("all", "none")
            ]
            for metric in ("survived", "births", "size"):
                differences[f"{key}-pure-{metric}"] = (
                    getattr(all_on, metric).double() - getattr(all_off, metric).double()
                )
            rare = results[Condition(basal, price, "rare")]
            common = results[Condition(basal, price, "common")]
            isolated = common[0].size - common[1]
            differences[key + "-rare-numbers"] = rare[1] - isolated
            differences[key + "-rare-persistence"] = (
                rare[1].gt(0).double() - isolated.gt(0).double()
            )
        for metric in ("joint", "uniform", "learning", "pure-survived"):
            low = differences[f"{basal:g}-{PRICES[0]:g}-{metric}"]
            high = differences[f"{basal:g}-{PRICES[-1]:g}-{metric}"]
            differences[f"{basal:g}-low-minus-high-{metric}"] = low - high
    return {
        "conditions": summaries,
        "ages": ages,
        "effects": {
            k: paired_estimate(values, seed=BOOT) for k, values in differences.items()
        },
    }


def study(root, device, *, cfg=Community(), audit=False, resume=False):
    data = collect(root, device, cfg=cfg, resume=resume, audit=audit)
    summary = summarize(data)
    path = root / "summary.json"
    if audit:
        if summary != load(path):
            raise ValueError(
                "Published selection summary differs from archived populations"
            )
    else:
        save(path, summary)
    print("Verified", cfg.worlds * len(data), "population runs")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/pump-access"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(args.out, args.device, resume=args.resume, audit=args.audit)
