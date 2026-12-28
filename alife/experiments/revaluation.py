"""Evolve a private link from the regulatory history to reinforcement."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import lineages
from alife.analysis.estimates import paired_blocks
from alife.core import Genome, Trait
from alife.experiments import brood as b
from alife.experiments import plasticity as p
from alife.experiments import rivals as x
from alife.experiments import valuation as v
from alife.experiments.archive import load, save
from alife.habitats.brood import build
from alife.habitats.roaming import RenewalCycle
from alife.learning.segments import rollout
from alife.neural.motor_history import Practice
from alife.neural.valuation import RegulatedChange

OUT = Path("runs/revaluation")
SEEDS = v.SEEDS
DESIGN = replace(p.DESIGN, first=203101)
BOOT = 203201
DONOR = 204101
GROUND = 205101
MATRIX = tuple((k + "_1", k + "_2") for k in v.TRAITS[:3])
SLOPES = tuple(k for pair in MATRIX for k in pair)
TRAITS = (*v.TRAITS, *SLOPES)
SURVEY = p.Survey(TRAITS)
SUPPLY = {"steady": 0.40, "cycle": RenewalCycle(0.30, 0.50, 16)}
EXPRESSION = ("active", "silent")
ARMS = tuple(f"{m}.{r}.{a}" for m in b.MODES for r in SUPPLY for a in EXPRESSION)
PRIMARY = "latent.cycle.active-silent.advantage"
OBSERVED = (
    "updates",
    "changed",
    "magnitude",
    "fuel_shift",
    "integrity_shift",
    "export_shift",
)


def engine(model, regime, expression, *, life=b.LIFE, genome=None, debug=False):
    if regime not in SUPPLY or expression not in EXPRESSION:
        raise ValueError("Unknown renewal regime or expression")
    if genome is None:
        locus = Trait(0.0, mutation=v.MUTATION, low=-1.5, high=1.5)
        genome = Genome(**dict.fromkeys(TRAITS, locus))
    readout = RegulatedChange(
        v.TRAITS[:2], MATRIX, offset="export", enabled=expression == "active"
    )
    policy = Practice(
        model, (12.0, 12.0), b.RULE, outflow_key="outflow", transition=readout
    )
    return build(
        policy, genome, life, regrowth=SUPPLY[regime], sense_outflow=True, debug=debug
    )


def observe(sim):
    census = p.measure(sim, SURVEY)

    def record(before, step):
        base = census(before, step)
        parent = before.groups[b.GROUP]
        signals = step.records[b.GROUP].signals
        eligible = parent.alive & (parent.age > 0)
        prior = parent.memory["has_reading"]
        invalid = (parent.alive & (eligible != prior)).any(1)
        difference = (signals["change"] - signals["fixed_change"]).abs()
        fixed = torch.stack([parent.genes[k] for k in v.TRAITS[:3]], -1)
        shift = (signals["valuation"] - fixed).abs()
        amounts = torch.stack(
            (eligible, difference > 1e-6, difference, *shift.unbind(-1)), -1
        )
        extras = (amounts.double() * eligible[..., None]).sum(1)
        errors = base[:, -1].bool() | invalid
        return torch.cat((extras, base[:, :-1], errors[:, None]), -1)

    return record


@torch.inference_mode()
def run(sim, seed, design=DESIGN, *, block=b.BLOCK, capture=0):
    start = sim.start(design.worlds, seed=seed)
    records, changes = [], []
    for state, totals in rollout(
        sim, start, design.ticks, observe(sim), block=block, capture=capture
    ):
        if totals[:, -1].any():
            raise ValueError("Physical balance, private state or timing failed")
        changes.append(totals[:, : len(OBSERVED)])
        records.append(
            torch.cat((totals[:, len(OBSERVED) : -1], p.census(state, SURVEY)), -1)
        )
    row = p.archive(state.groups[b.GROUP], sim.habitat.life, records, SURVEY)
    row["changes"] = dict(
        zip(OBSERVED, torch.stack(changes).cpu().movedim(-1, 0).tolist(), strict=True)
    )
    return row


def inspect(row, expression, design=DESIGN, life=b.LIFE):
    base = dict(row)
    if expression not in EXPRESSION or set(base.get("changes", {})) != set(OBSERVED):
        raise ValueError("Missing private measurements or unknown expression")
    changes = {
        k: torch.tensor(a, dtype=torch.double) for k, a in base.pop("changes").items()
    }
    h = p.validate_history(base, True, design, life, SURVEY)
    if any(
        x.shape != h["size"].shape
        or not x.isfinite().all()
        or (x < 0).any()
        or (x.diff(dim=0) < 0).any()
        or x.diff(dim=0)[h["size"][:-1] == 0].any()
        for x in changes.values()
    ):
        raise ValueError("Invalid cumulative private measurements")
    n = changes["updates"]
    # Each body has one decision without feedback. Children born on
    # the last step have not yet acted. Each earlier birth left one receipt.
    if (
        (n != h["decisions"] - life.founders - h["receipts"]).any()
        or (changes["changed"] > n).any()
        or (changes["changed"] != changes["changed"].round()).any()
        or (changes["magnitude"] < 1e-6 * changes["changed"]).any()
        or (changes["magnitude"] > 3.01 * (24 + 2 * life.transfer) * n).any()
        or any((changes[k] > 3 * n).any() for k in OBSERVED[3:])
        or expression == "silent"
        and any(changes[k].any() for k in OBSERVED[1:])
    ):
        raise ValueError("Update count or measured effects disagree with expression")
    fields = (
        "occupied",
        "duration",
        "births",
        "decisions",
        "fraction_adapted",
        "intake",
        "refill",
        "size",
        *("last_" + k for k in TRAITS),
    )
    result = {k: h[k].mean(1) for k in fields}
    # Calculate a mean per experienced transition within each fit.
    total = n.sum(1)
    result["updates"] = total
    for k in OBSERVED[1:]:
        result[k] = changes[k].sum(1) / total if (total > 0).all() else None
    return result


def rivals(model, regime, donors, reverse, *, life=b.LIFE, debug=False):
    """Offer each inherited matrix a competitor with the same fixed weights."""
    if donors.ndim != 2 or donors.shape[-1] != len(TRAITS):
        raise ValueError("Use one complete genotype per donor")
    original = dict(zip(TRAITS, donors.unbind(-1), strict=True))
    variant = {
        k: torch.zeros_like(value) if k in SLOPES else value
        for k, value in original.items()
    }
    genome = lineages.compete(
        original, variant, founders=life.founders, slots=life.slots, reverse=reverse
    )
    return engine(model, regime, "active", life=life, genome=genome, debug=debug)


def trial(
    seed,
    arm,
    out,
    *,
    root=v.ROOT,
    design=DESIGN,
    life=b.LIFE,
    ticks=x.TICKS,
    block=b.BLOCK,
    capture=0,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
):
    if seed not in SEEDS or arm not in ARMS or sum((resume, audit, reproduce)) > 1:
        raise ValueError("Use one registered treatment and one archive operation")
    mode, regime, expression = arm.split(".")
    path = out / f"{arm}-{seed}.json.gz"
    rate = SUPPLY[regime]
    i = SEEDS.index(seed)
    config = {
        "fit": seed,
        "arm": arm,
        "life": asdict(life),
        "rule": asdict(b.RULE),
        "seed": design.first + i,
        "ticks": list(design.ticks),
        "worlds": design.worlds,
        "block": block,
        "rate": asdict(rate) if isinstance(rate, RenewalCycle) else rate,
        "mutation": v.MUTATION,
        "traits": list(TRAITS),
        "samples": DONOR + i,
        "competition": GROUND + i,
        "test_ticks": list(ticks),
        "columns": list(x.COLUMNS),
        "source": hashlib.sha256(
            (root / f"{mode}-{seed}.json.gz").read_bytes()
        ).hexdigest(),
    }
    model = b.h.read(root, mode, seed)
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != config:
            raise ValueError("Changed policy, population or transfer procedure")
        row, histories = saved["population"], saved["contests"]
    if not reuse or reproduce:
        sim = engine(model, regime, expression, life=life).to(device)
        population = run(sim, config["seed"], design, block=block, capture=capture)
        if reproduce and population != row:
            raise ValueError("Population, valuation or private history changed")
        row = population
    result = inspect(row, expression, design, life)
    worlds, donors = x.sample_survivors(row, config["samples"], life, survey=SURVEY)
    origin = {"worlds": worlds.tolist(), "genes": donors.tolist()}
    if reuse and saved["donors"] != origin:
        raise ValueError("Changed donor eligibility or sampling")
    if not reuse or reproduce:
        records = []
        if len(donors):
            for reverse in (False, True):
                sim = rivals(model, regime, donors, reverse, life=life).to(device)
                data = x.follow(
                    sim,
                    len(donors),
                    config["competition"],
                    ticks=ticks,
                    block=block,
                    capture=capture,
                )
                records.append(data.tolist())
        if reproduce and histories != records:
            raise ValueError("Lineage outcomes changed")
        histories = records
    result.update(x.compare(histories, len(donors), ticks=ticks, life=life))
    result["sources"] = torch.tensor([len(worlds)])
    if not reuse:
        save(
            path,
            {
                "settings": config,
                "population": row,
                "donors": origin,
                "contests": histories,
                "torch": str(torch.__version__),
                "device": str(device),
            },
        )
    return result


def contrasts(rows):
    if set(rows) != set(ARMS):
        raise ValueError("Include every source population")

    def difference(a, z):
        return a - z if a is not None and z is not None else None

    out = {arm + "." + k: t for arm, row in rows.items() for k, t in row.items()}
    for mode in b.MODES:
        for regime in SUPPLY:
            base = f"{mode}.{regime}."
            for k, a in rows[base + "active"].items():
                out[base + "active-silent." + k] = difference(
                    a, rows[base + "silent"][k]
                )
        for tag in ("active", "silent", "active-silent"):
            key = tag + ".advantage"
            out[f"{mode}.cycle-steady.{key}"] = difference(
                out[f"{mode}.cycle.{key}"], out[f"{mode}.steady.{key}"]
            )
    return out


def study(
    out=OUT,
    *,
    arms=ARMS,
    seeds=SEEDS,
    design=DESIGN,
    ticks=x.TICKS,
    repeats=32768,
    **kwargs,
):
    if any(
        not a or len(a) != len(set(a)) or set(a) - set(valid)
        for a, valid in ((arms, ARMS), (seeds, SEEDS))
    ):
        raise ValueError("Use distinct fits and conditions")
    fits = {}
    for seed in seeds:
        rows = {}
        for arm in arms:
            start = monotonic()
            row = trial(seed, arm, out, design=design, ticks=ticks, **kwargs)
            rows[arm] = row
            names = ("sources", "births", "changed", "magnitude", "advantage")
            print(
                seed,
                arm,
                *(
                    f"{k}={row[k][-1]:.5f}" if row[k] is not None else f"{k}=undefined"
                    for k in names
                ),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
        if set(arms) == set(ARMS):
            fits[seed] = contrasts(rows)
            primary = fits[seed][PRIMARY]
            print(
                seed,
                PRIMARY,
                None if primary is None else round(float(primary[-1]), 5),
                flush=True,
            )
    if set(fits) == set(SEEDS):
        path = out / "summary.json"
        summary = paired_blocks(fits, SEEDS, development=0, seed=BOOT, repeats=repeats)
        summary.update(ticks=list(design.ticks), test_ticks=list(ticks))
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Population or transfer estimates changed")
        else:
            save(path, summary)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=v.ROOT)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    group = parser.add_mutually_exclusive_group()
    for operation in ("resume", "reproduce", "audit"):
        group.add_argument("--" + operation, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
