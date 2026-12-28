"""Transplant inherited learning rates into solitary, inexperienced bodies."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_blocks
from alife.core import FounderGenome
from alife.experiments import motor_history as m
from alife.experiments import plasticity as p
from alife.experiments.archive import load, save
from alife.habitats.roaming import stores
from alife.learning.segments import rollout

b = p.b
POPULATIONS = Path("results/brood/populations")
OUT = Path("runs/offspring")
DESIGN = b.Design(p.DESIGN.worlds, 194101, (48, 192))
BOOT = 194201
BODIES = {
    "anchor": m.Body(regrowth=0.30),
    "scarce": m.Body(),
    "enough": m.Body(regrowth=0.50),
    "flow": m.Body(regrowth=0.30, transport=True),
    "stride": m.Body(regrowth=0.30, anchored=False),
    "anchor3": m.Body(regrowth=0.30, dim=3),
}
ARMS = tuple(f"{mode}.{body}" for mode in b.MODES for body in BODIES)
PRIMARY = "immediate.anchor.active.inherited-zero.lifetime"
TREATMENTS = ("inherited", "reverse", "marker")
REFERENCES = ("zero", "unit")
METRICS = (
    "lifetime",
    "early",
    "survived",
    "meals",
    "intake",
    "damage",
    "starved",
    "injured",
    "both",
    "adapted",
)
PREFIX = ("first", "second")
COLUMNS = (*METRICS, *PREFIX)


def donors(
    seed,
    mode,
    populations,
    *,
    root=b.ROOT,
    extra=p.EXTRA,
    source=p.DESIGN,
    life=b.LIFE,
    block=b.BLOCK,
):
    """Validate each source against its own arm, training archive and census."""
    masks, traits, digests = {}, {}, {}
    for history in p.EXPRESS:
        key = f"{mode}.anchor.{history}"
        p.trial(
            seed,
            key,
            populations,
            root=root,
            extra=extra,
            design=source,
            life=life,
            block=block,
            audit=True,
        )
        path = populations / f"{key}-{seed}.json.gz"
        row = load(path)["results"]
        size = torch.tensor(row["history"]["size"][-1])
        masks[history], raw = p.endpoints(row["endpoint"], size, life)
        traits[history] = raw.float()
        digests[history] = hashlib.sha256(path.read_bytes()).hexdigest()
    return masks, traits, digests


def assignments(traits):
    """A donor's marker is a control for the effect of an unrelated inherited value."""
    if set(traits) != set(p.EXPRESS):
        raise ValueError("Need both source populations")
    template = traits["active"][..., 0]
    if any(
        x.shape != (*template.shape, 2)
        or x.ndim != 3
        or not x.isfinite().all()
        or (x.abs() > 1.5).any()
        for x in traits.values()
    ):
        raise ValueError("Need a bounded pair of values per source position")
    rates = {"zero": torch.zeros_like(template), "unit": torch.ones_like(template)}
    for history in p.EXPRESS:
        coefficient, marker = traits[history].unbind(-1)
        rates[history + ".inherited"] = coefficient
        rates[history + ".reverse"] = -coefficient
        rates[history + ".marker"] = marker
    return rates


def observer(before, step, *, early):
    """Verify reserves while the step record still contains the terminal stores."""
    prior = before.groups[b.GROUP]
    pop = step.state.groups[b.GROUP]
    record = step.records[b.GROUP]
    active = prior.alive
    age = prior.age
    command = record.actions["intake"]
    data = record.events
    amount, damage = data["received"], data["damage"]
    energy, tissue = stores(prior.body).unbind(-1)
    expect = torch.stack(
        ((energy + amount - 2).clamp(0, 12), (tissue + 1 - damage).clamp(0, 12)), -1
    )
    empty, hurt = data["after"].eq(0).unbind(-1)
    change = record.signals["sensitivity"].ne(0).any(-1)
    fail = (
        (((expect - data["after"]).abs().amax(-1) > 1e-5) & active)
        | ((stores(pop.body) != data["after"]).any(-1) & pop.alive)
        | (record.died != (active & (empty | hurt)))
        | (change & ((age < 2) | prior.genes["plasticity"].eq(0)))
        | (pop.alive & (pop.memory["commands"][..., 0] != command))
        | ((amount > 0) != command.ne(0))
        | ((damage != amount) & damage.ne(0))
        | record.newborn
    )
    return torch.stack(
        (
            pop.alive,  # time alive is counted after each action
            pop.alive & age.eq(early - 1),
            amount > 0,
            amount,
            damage,
            active & empty & ~hurt,
            active & hurt & ~empty,
            active & empty & hurt,
            change,
            command * age.eq(0),
            command * age.eq(1),
            fail,
        ),
        -1,
    )[:, 0]


@torch.inference_mode()
def follow(
    model, body, rate, seed, design=DESIGN, *, block=b.BLOCK, device="cpu", capture=0
):
    if rate.ndim != 2 or rate.size(0) != design.worlds or len(design.ticks) != 2:
        raise ValueError("Require one rate per position and two life checkpoints")
    value = rate.reshape(-1, 1).float()
    genome = FounderGenome(
        b.genes(0), {"plasticity": value, "marker": torch.zeros_like(value)}
    )
    sim = m.engine(model, "learn", body, genome=genome, gain_gene="plasticity").to(
        device
    )
    start = sim.start(value.numel(), seed=seed)
    pop = start.groups[b.GROUP]
    if (
        not pop.alive.all()
        or pop.age.any()
        or not torch.equal(pop.genes["plasticity"].cpu(), value.cpu())
        or pop.memory["occupied"].any()
        or pop.memory["history"].any()
        or pop.memory["pool"].any()
        or pop.memory["sensitivity"].any()
        or not pop.memory["commands"].eq(-1).all()
    ):
        raise ValueError("Donor information crossed the birth boundary")
    # Count the early census inside the block. Re-keying draws at decision
    # 48 would change the future stream relative to the planned 32-step blocks.
    measure = partial(observer, early=design.ticks[0])
    visits = rollout(
        sim, start, design.ticks[-1:], measure, block=block, capture=capture
    )
    ((end, totals),) = visits
    if totals[:, -1].any():
        raise ValueError("Inconsistent reserve, choice, learning or death")
    if not torch.equal(totals[:, 0].ge(design.ticks[0]), totals[:, 1].bool()):
        raise ValueError("Early survival disagrees with decisions")
    return (
        torch.cat(
            (
                totals[:, :2],
                end.groups[b.GROUP].alive,
                totals[:, 2:-1],
            ),
            -1,
        )
        .cpu()
        .reshape(*rate.shape, -1)
    )


def pack(values):
    return {
        k: (v if k in ("intake", "damage") else v.long()).tolist()
        for k, v in zip(COLUMNS, values.unbind(-1), strict=True)
    }


def inspect(data, rate, body, design=DESIGN):
    if set(data) != set(COLUMNS):
        raise ValueError("Incomplete life measurements")
    x = {k: torch.tensor(data[k], dtype=torch.double) for k in COLUMNS}
    if any(
        v.shape != rate.shape
        or not v.isfinite().all()
        or (v < 0).any()
        or (k not in ("intake", "damage") and v.ne(v.round()).any())
        for k, v in x.items()
    ):
        raise ValueError("Invalid donor measurements")
    t = x["lifetime"]
    alive = x["survived"]
    decisions = t + 1 - alive
    if (
        (t > design.ticks[-1]).any()
        or x["early"].ne(t >= design.ticks[0]).any()
        or alive.ne(t == design.ticks[-1]).any()
        or (x["starved"] + x["injured"] + x["both"] + alive != 1).any()
        or (x["meals"] > decisions).any()
        or (x["intake"] > 5 * x["meals"] + 1e-5).any()
        or not torch.equal(x["intake"] > 0, x["meals"] > 0)
        or (x["damage"] > x["intake"] + 1e-5).any()
        or (x["adapted"] > (decisions - 2).clamp_min(0)).any()
        or x["adapted"][rate == 0].any()
        or (x["first"] > body.tips).any()
        or (x["second"] > body.tips).any()
        or x["second"][t == 0].any()
        or (x["first"].gt(0).long() + x["second"].gt(0) > x["meals"]).any()
    ):
        raise ValueError("Invalid survival time, action history or meal totals")
    return torch.stack([x[k] for k in COLUMNS], -1)


def compare(values, masks, rates):
    if set(values) != set(rates) or set(masks) != set(p.EXPRESS):
        raise ValueError("Incomplete transfer")
    zero = values["zero"]
    for name, x in values.items():
        same = rates[name].eq(0)
        if not torch.equal(x[..., -2:], zero[..., -2:]) or not torch.equal(
            x[same], zero[same]
        ):
            raise ValueError("Opening actions or zero-rate lives changed")
    out = {}
    effects = {}
    shared = masks["active"].any(1) & masks["silent"].any(1)
    out["matched.worlds"] = shared.double().sum().view(1)

    def store(label, rows, keep):
        means = rows[keep].mean(0) if keep.any() else [None] * len(METRICS)
        for k, v in zip(METRICS, means, strict=True):
            out[label + "." + k] = v.view(1) if v is not None else None

    for history in p.EXPRESS:
        present = masks[history]
        count = present.sum(1)
        use = count > 0
        out[history + ".worlds"] = use.double().sum().view(1)
        out[history + ".donors"] = count.double().sum().view(1)
        per_world = {}
        for arm in (*REFERENCES, *TREATMENTS):
            label = arm if arm in REFERENCES else history + "." + arm
            x = values[label][..., : len(METRICS)]
            # Average each population first. Larger populations get no extra votes.
            per_world[arm] = (x * present[..., None]).sum(1) / count.clamp_min(1)[
                :, None
            ]
            store(history + "." + arm, per_world[arm], use)
        for arm in (*REFERENCES, "marker", "reverse"):
            diff = per_world["inherited"] - per_world[arm]
            store(history + ".inherited-" + arm, diff, use)
        effects[history] = per_world["inherited"] - per_world["zero"]
        store("matched." + history, effects[history], shared)
    store("matched.active-silent", effects["active"] - effects["silent"], shared)
    return out


def trial(
    seed,
    arm,
    out,
    *,
    populations=POPULATIONS,
    root=b.ROOT,
    extra=p.EXTRA,
    design=DESIGN,
    source=p.DESIGN,
    life=b.LIFE,
    block=b.BLOCK,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
):
    if (
        arm not in ARMS
        or seed not in p.SEEDS
        or design.worlds != source.worlds
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError(
            "Use compatible histories, test bodies and one archive operation"
        )
    mode, name = arm.split(".")
    body = BODIES[name]
    masks, traits, digests = donors(
        seed,
        mode,
        populations,
        root=root,
        extra=extra,
        source=source,
        life=life,
        block=block,
    )
    rates = assignments(traits)
    cfg = {
        "fit": seed,
        "arm": arm,
        "source": digests,
        "positions": life.slots,
        "worlds": design.worlds,
        "ticks": list(design.ticks),
        "block": block,
        "body": asdict(body),
        "rule": asdict(b.RULE),
        "seed": design.first + p.SEEDS.index(seed),
    }
    path = out / f"{arm}-{seed}.json.gz"
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if (
            saved["settings"] != cfg
            or set(saved["lives"]) != set(rates)
            or not audit
            and saved["device"] != str(device)
        ):
            raise ValueError("Wrong source, conditions or measurements")
        raw = saved["lives"]
    if not reuse or reproduce:
        model = b.h.read(extra if seed in b.h.EXTRA else root, mode, seed)
        runs = {}
        for k, rate in rates.items():
            x = follow(
                model,
                body,
                rate,
                cfg["seed"],
                design,
                block=block,
                device=device,
                capture=capture,
            )
            runs[k] = pack(x)
            if reproduce and runs[k] != raw[k]:
                raise ValueError("Transferred lives changed on replay")
        raw = runs
    values = {k: inspect(raw[k], rate, body, design) for k, rate in rates.items()}
    metrics = compare(values, masks, rates)
    if not reuse:
        save(
            path,
            {
                "settings": cfg,
                "lives": raw,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return metrics


def study(out=OUT, *, arms=ARMS, seeds=p.SEEDS, repeats=32768, **kwargs):
    if any(
        not a or len(set(a)) != len(a) or set(a) - set(z)
        for a, z in ((arms, ARMS), (seeds, p.SEEDS))
    ):
        raise ValueError("Use distinct known settings and seeds")
    fits = {}
    for seed in seeds:
        row = {}
        for arm in arms:
            start = monotonic()
            metrics = trial(seed, arm, out, **kwargs)
            for label, value in metrics.items():
                row[arm + "." + label] = value
            print(
                seed,
                arm,
                int(metrics["active.worlds"]),
                "populations",
                int(metrics["active.donors"]),
                "donors",
                *(
                    f"{k}={float(metrics[k]):.5f}"
                    if metrics[k] is not None
                    else f"{k}=missing"
                    for k in (
                        "active.inherited-zero.lifetime",
                        "silent.inherited-zero.lifetime",
                        "matched.active-silent.lifetime",
                    )
                ),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
        fits[seed] = row
    reference = set(arms) == {"immediate.anchor"}
    if set(seeds) == set(p.SEEDS) and (reference or set(arms) == set(ARMS)):
        summary = paired_blocks(
            fits, p.SEEDS, development=5, seed=BOOT, repeats=repeats, chunk=192
        )
        path = out / ("reference.json" if reference else "summary.json")
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Transfer estimates changed")
        else:
            save(path, summary)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--populations", type=Path, default=POPULATIONS)
    parser.add_argument("--root", type=Path, default=b.ROOT)
    parser.add_argument("--extra", type=Path, default=p.EXTRA)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=p.SEEDS, default=p.SEEDS
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    group = parser.add_mutually_exclusive_group()
    for operation in ("resume", "audit", "reproduce"):
        group.add_argument("--" + operation, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
