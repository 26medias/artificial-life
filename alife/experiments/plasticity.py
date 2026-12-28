"""Can a propensity for private learning spread through births and deaths?"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.cohorts import values
from alife.analysis.demography import contributions, mean_living
from alife.analysis.estimates import paired_blocks
from alife.analysis.parenthood import debit_effect
from alife.experiments import brood as b
from alife.experiments.archive import load, save
from alife.habitats.roaming import stores
from alife.learning.segments import rollout

OUT = Path("runs/brood/populations")
EXTRA = Path("results/brood/policies")
SEEDS = b.h.SEEDS + b.h.EXTRA
DESIGN = b.Design(worlds=64, first=193101, ticks=(64, 128, 256, 512, 1024, 2048))
BOOT = 193201
EXPRESS = ("active", "silent")
SETTINGS = {
    "anchor": ("anchor", 0.30),
    "stride": ("stride", 0.30),
    "flow": ("flow", 0.30),
    "scarce": ("anchor", 0.25),
}
ARMS = tuple(
    f"{mode}.{k}.{arm}" for mode in b.MODES for k in SETTINGS for arm in EXPRESS
)
PRIMARY = "immediate.anchor.active-silent.last_plasticity"
COUNTS = (
    "births",
    "deaths",
    "expired",
    "starved",
    "injured",
    "both",
    "decisions",
    "duration",
    "adapted",
)
CONTINUOUS = ("intake", "damage", "out_energy", "out_tissue", "refill")
CREDIT = ("receipts", "negative", "restored_negative", "repeat_delta", "variation")
PARTS = ("birth", "death", "transmission", "extinct")


@dataclass(frozen=True)
class Survey:
    """A census of bounded scalar loci and optional parental interventions."""

    traits: tuple[str, ...]
    debit: bool = False

    @property
    def columns(self):
        effects = CREDIT if self.debit else ("receipts",)
        return (
            *COUNTS,
            *CONTINUOUS,
            *effects,
            *(f"{k}_{j}" for j in PARTS for k in self.traits),
            "size",
            "max_gen",
            "energy",
            "tissue",
            "stock",
            *self.traits,
            *("spread_" + k for k in self.traits),
            "parents",
        )

    @property
    def integers(self):
        effects = CREDIT[:3] if self.debit else ("receipts",)
        return (*COUNTS, *effects, "size", "max_gen", "parents")

    def __post_init__(self):
        if not self.traits or len(set(self.columns)) != len(self.columns):
            raise ValueError("Use distinct trait and accounting field names")


SURVEY = Survey(b.TRAITS, debit=True)
COLUMNS = SURVEY.columns


def newborn_check(pop, newborn, life):
    zero = (
        pop.memory["sensitivity"].eq(0).all(-1)
        & pop.memory["pool"].eq(0).all(-1)
        & pop.memory["history"].eq(0).all((-2, -1))
        & ~pop.memory["occupied"].any(-1)
        & pop.memory["commands"].eq(-1).all(-1)
        & pop.memory["score"].eq(0).all(-1)
        & pop.memory["earlier_score"].eq(0).all(-1)
        & pop.memory["measurement"].eq(0)
        & pop.memory["baseline"].eq(0)
        & ~pop.body["paid"]
        & pop.age.eq(0)
        & stores(pop.body).eq(life.transfer).all(-1)
    )
    if "has_reading" in pop.memory:
        zero &= (
            ~pop.memory["has_reading"]
            & pop.memory["prior_readings"].eq(0).all(-1)
            & pop.memory["prior_context"].eq(0).all(-1)
        )
    return (~zero & newborn).any(1)


def measure(sim, survey=SURVEY):
    life = sim.habitat.life
    controller = sim.groups[b.GROUP].controller

    def sample(before, step):
        parent = before.groups[b.GROUP]
        pop = step.state.groups[b.GROUP]
        record = step.records[b.GROUP]
        born, died, invalid = b.counts(before, step)
        invalid |= newborn_check(pop, record.newborn, life)
        alive = parent.alive
        survived = alive & ~record.died
        event = record.events
        t = record.signals["sensitivity"]
        active = (t != 0).any(-1)
        if not controller.learn:
            invalid |= active.any(1)
        empty, hurt = ((event["after"] <= 0) & alive.unsqueeze(-1)).unbind(-1)
        counts = torch.stack(
            (
                born,
                died,
                event["expired"].sum(1),
                (empty & ~hurt).sum(1),
                (hurt & ~empty).sum(1),
                (empty & hurt).sum(1),
                parent.size,
                alive.any(1),
                active.sum(1),
            ),
            -1,
        )
        final = (event["after"].double() * survived[..., None]).sum(1)
        new = stores(pop.body).double().sum(1)
        # A winning parent transfers from both reserves, leaving their total unchanged.
        invalid |= (new - final).abs().amax(-1) > 2e-5
        prior = stores(parent.body).double().sum(1)
        food = event["received"].double().sum(1)
        damage = event["damage"].double().sum(1)
        costs = prior + torch.stack((food, parent.size), -1) - final
        field = before.fields["stock"].double().flatten(1).sum(1)
        current = step.state.fields["stock"].double().flatten(1).sum(1)
        refill = current - field + food
        nominal = sim.habitat.renewal_rate(before.fields) * (320 - field + food)
        invalid |= (refill - nominal).abs() > 5e-5
        invalid |= (costs < -2e-5).any(1)
        flows = torch.stack((food, damage, *costs.unbind(-1), refill), -1)
        old = values(parent, survey.traits).double()
        now = values(pop, survey.traits).double()
        terms = contributions(parent, pop, record, old, now)
        # Each world goes extinct at most once. Save the preceding living mean.
        prior_mean = mean_living(old, parent)
        endpoint = prior_mean * ((parent.size > 0) & (pop.size == 0))[:, None]
        if survey.debit:
            credit = debit_effect(
                controller, parent, record, life.transfer, sim.habitat.meal.stores
            )
        else:
            credit = (parent.body["paid"] & alive).sum(1, keepdim=True)
        return torch.cat(
            (
                counts,
                flows,
                credit,
                terms["birth"],
                terms["death"],
                terms["transmission"],
                endpoint,
                invalid[:, None],
            ),
            -1,
        )

    return sample


def census(state, survey=SURVEY):
    pop = state.groups[b.GROUP]
    traits = values(pop, survey.traits).double()
    avg = mean_living(traits, pop)
    sd = mean_living((traits - avg[:, None]).square(), pop).sqrt()
    return torch.cat(
        (
            pop.size[:, None],
            pop.generation.amax(-1)[:, None],
            stores(pop.body).double().sum(1),
            state.fields["stock"].double().flatten(1).sum(1, keepdim=True),
            avg,
            sd,
            pop.body["paid"].sum(1, keepdim=True),
        ),
        -1,
    )


@torch.inference_mode()
def run(sim, seed, design=DESIGN, *, capture=0, block=b.BLOCK, survey=SURVEY):
    start = sim.start(design.worlds, seed=seed)
    records = []
    for state, totals in rollout(
        sim, start, design.ticks, measure(sim, survey), block=block, capture=capture
    ):
        if totals[:, -1].any():
            raise ValueError("Birth, reset, survival or physical balance failed")
        records.append(torch.cat((totals[:, :-1], census(state, survey)), -1))
    return archive(state.groups[b.GROUP], sim.habitat.life, records, survey)


def archive(pop, life, records, survey):
    """Preserve the census and the complete genotype of each surviving donor."""
    if not torch.equal(pop.next_id, life.founders + records[-1][:, 0].long()):
        raise ValueError("Number of identities disagrees with total births")
    table = torch.stack(records).cpu()
    integers = survey.integers
    return {
        "history": {
            k: (v.long() if k in integers else v).tolist()
            for k, v in zip(survey.columns, table.unbind(-1), strict=True)
        },
        "endpoint": values(pop, survey.traits)[pop.alive].tolist(),
    }


def endpoints(raw, size, life, survey=SURVEY):
    """Recover final genes. Empty worlds have no transferable sample."""
    data = torch.tensor(raw, dtype=torch.float32)
    width = len(survey.traits)
    flat = data.reshape(0, width) if not raw else data
    occupied = torch.arange(life.slots)[None, :] < size[:, None]
    if (
        flat.shape != (int(occupied.sum()), width)
        or not flat.isfinite().all()
        or (flat.abs() > 1.5).any()
    ):
        raise ValueError("Expected the bounded inherited traits of each living body")
    genes = torch.zeros((*occupied.shape, width), dtype=torch.double)
    genes[occupied] = flat.double()
    return occupied, genes


def validate_history(row, express, design, life, survey):
    if set(row) != {"history", "endpoint"} or set(row["history"]) != set(
        survey.columns
    ):
        raise ValueError("Missing history or group")
    h = {k: torch.tensor(v, dtype=torch.double) for k, v in row["history"].items()}
    if any(
        v.shape != (len(design.ticks), design.worlds) or not v.isfinite().all()
        for v in h.values()
    ):
        raise ValueError("Invalid observation or sample size")
    t = torch.tensor(design.ticks)[:, None]
    n = h["size"]
    live = n > 0
    if (
        any(
            (x != x.round()).any() or (x < 0).any()
            for x in (h[k] for k in survey.integers)
        )
        or any(
            (h[k].diff(dim=0) < 0).any() or h[k].diff(dim=0)[~live[:-1]].any()
            for k in (*COUNTS, "receipts", "intake", "damage")
        )
        or (n > life.slots).any()
        or (h["parents"] > n).any()
        or not n.eq(life.founders + h["births"] - h["deaths"]).all()
        or not h["deaths"]
        .eq(sum(h[k] for k in ("expired", "starved", "injured", "both")))
        .all()
        or (h["duration"] > t).any()
        or (h["duration"][live] != t.expand_as(n)[live]).any()
        or (h["decisions"] > life.slots * h["duration"]).any()
        or (h["decisions"] < h["duration"]).any()
        or (h["births"] > h["decisions"]).any()
        or (h["max_gen"] > t // life.mature).any()
        or (h["adapted"] > h["decisions"]).any()
        or (h["receipts"] != h["births"] - h["parents"]).any()
        or (not express and h["adapted"].any())
        or (
            survey.debit
            and (
                any(
                    (h[k].diff(dim=0) < 0).any() or h[k].diff(dim=0)[~live[:-1]].any()
                    for k in ("negative", "restored_negative", "variation")
                )
                or (h["negative"] > h["receipts"]).any()
                or (h["restored_negative"] > h["negative"]).any()
                or (h["repeat_delta"].abs() > h["variation"] + 1e-5).any()
                or (h["variation"] > h["receipts"] + 1e-5).any()
                or not express
                and (h["variation"].any() or h["repeat_delta"].any())
            )
        )
    ):
        raise ValueError(
            "Inconsistent population, private state or parental observations"
        )
    if (
        (h["intake"] > 5 * h["decisions"] + 1e-5).any()
        or (h["damage"] > h["intake"] + 1e-5).any()
        or any((h[k] < -1e-4).any() for k in (*CONTINUOUS, "energy", "tissue", "stock"))
        or (h["stock"] > 320.0001).any()
        or (320 + h["refill"] - h["intake"] - h["stock"]).abs().max() > 1e-5
    ):
        raise ValueError("Stock balance failed")
    for k, inflow in (("energy", "intake"), ("tissue", "decisions")):
        expected = life.initial * life.founders + h[inflow] - h["out_" + k]
        if (h[k] > 12 * n).any() or (expected - h[k]).abs().max() > 0.002:
            raise ValueError("Storage or debit balance failed")
    mask, genes = endpoints(row["endpoint"], n[-1], life, survey)
    for i, k in enumerate(survey.traits):
        selected = h[k + "_birth"] + h[k + "_death"]
        last = h[k] + h[k + "_extinct"]
        mean = genes[..., i].sum(1) / n[-1].clamp_min(1)
        sd = (
            ((genes[..., i] - mean[:, None]).square() * mask).sum(1)
            / n[-1].clamp_min(1)
        ).sqrt()
        if (
            (last.abs() > 1.5).any()
            or (h[k][~live] != 0).any()
            or (h[k + "_extinct"][live] != 0).any()
            or ((selected + h[k + "_transmission"] - last).abs() > 1e-7).any()
            or (h["spread_" + k] < 0).any()
            or (h["spread_" + k] > 1.5).any()
            or (mean - h[k][-1]).abs().max() > 1e-10
            or (sd - h["spread_" + k][-1]).abs().max() > 1e-10
        ):
            raise ValueError("Genetic census or decomposition failed")
        h["last_" + k] = last
        h["selection_" + k] = selected
    h["occupied"] = live.double()
    h["fraction_adapted"] = h["adapted"] / h["decisions"]
    return h


def inspect(row, express, design=DESIGN, life=b.LIFE):
    h = validate_history(row, express, design, life, SURVEY)
    live = h["occupied"].bool()
    h["last_difference"] = h["last_plasticity"] - h["last_marker"]
    summary = {k: v.mean(1) for k, v in h.items()}
    for label, keep in (("occupied", live[-1]), ("extinct", ~live[-1])):
        last = h["last_plasticity"][-1, keep]
        summary["last_if_" + label] = last.mean().view(1) if last.numel() else None
    opportunities = h["receipts"][-1].sum()
    for k in CREDIT[1:]:
        summary[k + "_rate"] = (
            (h[k][-1].sum() / opportunities).view(1) if opportunities else None
        )
    return summary


def contrasts(rows):
    if set(rows) != set(ARMS):
        raise ValueError("Need every matched arm")
    metrics = (
        "occupied",
        "duration",
        "births",
        "size",
        "decisions",
        "deaths",
        "expired",
        "starved",
        "injured",
        "both",
        "max_gen",
        "plasticity",
        "marker",
        "spread_plasticity",
        "last_plasticity",
        "last_marker",
        "last_if_occupied",
        "last_if_extinct",
        "last_difference",
        "selection_plasticity",
        "selection_marker",
        "plasticity_birth",
        "plasticity_death",
        "plasticity_transmission",
        "fraction_adapted",
        "receipts",
        *(k + "_rate" for k in CREDIT[1:]),
    )
    out = {}
    for mode in b.MODES:
        for scenario in SETTINGS:
            base = f"{mode}.{scenario}."
            for k in metrics:
                a, z = (rows[base + arm][k] for arm in EXPRESS)
                x = None if a is None or z is None else a - z
                for arm, val in zip(
                    (*EXPRESS, "active-silent"), (a, z, x), strict=True
                ):
                    out[base + arm + "." + k] = val
    for a, z in (
        ("immediate.anchor", "immediate.stride"),
        ("immediate.anchor", "immediate.flow"),
        ("immediate.anchor", "immediate.scarce"),
        ("immediate.anchor", "latent.anchor"),
    ):
        for key in ("last_plasticity", "occupied", "births", "selection_plasticity"):
            name = ".active-silent." + key
            out[a + "-" + z + name] = out[a + name] - out[z + name]
    return out


def summarize(fits, design=DESIGN, *, repeats=32768):
    summary = paired_blocks(fits, SEEDS, development=4, seed=BOOT, repeats=repeats)
    return {**summary, "ticks": list(design.ticks)}


def trial(
    seed,
    arm,
    out,
    *,
    root=b.ROOT,
    extra=EXTRA,
    design=DESIGN,
    life=b.LIFE,
    block=b.BLOCK,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
):
    if arm not in ARMS or seed not in SEEDS or sum((audit, resume, reproduce)) > 1:
        raise ValueError("Unknown arm or incompatible archive operations")
    mode, setting, expression = arm.split(".")
    express = expression == "active"
    body, rate = SETTINGS[setting]
    folder = extra if seed in b.h.EXTRA else root
    path = out / f"{arm}-{seed}.json.gz"
    cfg = {
        "fit": seed,
        "arm": arm,
        "debit_units": "raw_per_reserve",
        "life": asdict(life),
        "rule": asdict(b.RULE),
        "seed": design.first + SEEDS.index(seed),
        "ticks": list(design.ticks),
        "worlds": design.worlds,
        "block": block,
        "rate": rate,
        "mutation": 0.15,
        "source": hashlib.sha256(
            (folder / f"{mode}-{seed}.json.gz").read_bytes()
        ).hexdigest(),
    }
    model = b.h.read(folder, mode, seed)
    use = audit or reproduce or (resume and path.exists())
    if use:
        saved = load(path)
        if saved["settings"] != cfg:
            raise ValueError("Changed weights, lifetime or environment")
        row = saved["results"]
    if not use or reproduce:
        sim = b.engine(model, body, life, express=express, regrowth=rate).to(device)
        new = run(sim, cfg["seed"], design, block=block, capture=capture)
        if reproduce and new != row:
            raise ValueError("Population trajectory changed on replay")
        row = new
    result = inspect(row, express, design, life)
    if not use:
        save(
            path,
            {
                "settings": cfg,
                "results": row,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return result


def study(out=OUT, *, arms=ARMS, seeds=SEEDS, repeats=32768, design=DESIGN, **kwargs):
    if any(
        not a or len(a) != len(set(a)) or set(a) - set(z)
        for a, z in ((arms, ARMS), (seeds, SEEDS))
    ):
        raise ValueError("Use distinct known conditions")
    fits = {}
    for seed in seeds:
        data = {}
        for arm in arms:
            t = monotonic()
            result = trial(seed, arm, out, design=design, **kwargs)
            data[arm] = result
            print(
                seed,
                arm,
                *[
                    f"{k}={result[k][-1]:.5f}"
                    for k in (
                        "occupied",
                        "births",
                        "last_plasticity",
                        "last_marker",
                        "fraction_adapted",
                    )
                ],
                "seconds",
                round(monotonic() - t, 2),
                flush=True,
            )
        if set(arms) == set(ARMS):
            fits[seed] = contrasts(data)
            print(seed, PRIMARY, round(float(fits[seed][PRIMARY][-1]), 5), flush=True)
    if set(fits) == set(SEEDS):
        path = out / "summary.json"
        summary = summarize(fits, design, repeats=repeats)
        if kwargs.get("reproduce") or kwargs.get("audit"):
            if load(path) != summary:
                raise ValueError("Changed population estimates")
        else:
            save(path, summary)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=b.ROOT)
    parser.add_argument("--extra", type=Path, default=EXTRA)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    group = parser.add_mutually_exclusive_group()
    for operation in ("resume", "reproduce", "audit"):
        group.add_argument("--" + operation, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
