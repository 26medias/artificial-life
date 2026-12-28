"""Measure a parent's ability to provide for emigrants under competition."""

from __future__ import annotations

import argparse
import base64
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_blocks
from alife.core import Engine, FounderGenome, Organism
from alife.experiments import plasticity as p
from alife.experiments.archive import load, save
from alife.habitats.brood import Growth, Outflow, Provisioning
from alife.habitats.roaming import Tips, stores
from alife.learning.segments import trace_blocks
from alife.neural.motor_history import Practice
from alife.spatial import Box, Grid, circle

b = p.b
OUT = Path("runs/fecundity")
LIFE = replace(b.LIFE, slots=12)
DESIGN = b.Design(worlds=256, first=195101, ticks=(192,))
BOOT = 195201
RATES = {"scarce": 0.25, "usual": 0.30, "enough": 0.50}
DENSITIES = ("alone", "shared")
ARMS = tuple(
    f"{mode}.{supply}.{crowd}"
    for mode in b.MODES
    for supply in RATES
    for crowd in DENSITIES
)
# pay, learn, correct the motor update for outflow
CASES = {
    "fixed": (True, False, False),
    "learn": (True, True, False),
    "adjust": (True, True, True),
    "keep_fixed": (False, False, False),
    "keep_learn": (False, True, False),
}
DEVELOPMENT = (*p.SEEDS[:5], *p.SEEDS[8:10])
ORDER = DEVELOPMENT + tuple(s for s in p.SEEDS if s not in DEVELOPMENT)
PRIMARY = "immediate.usual.shared.learn-fixed.payments"
COLUMNS = (
    "food",
    "damage",
    "adapted",
    "neighbor_food",
    "neighbor_payments",
    "neighbor_decisions",
)
DEATHS = ("starved", "injured", "both", "expired")


def engine(model, life, rate, case, *, debug=False):
    pay, learn, account = CASES[case]
    grid = Grid(Box((8.0, 8.0), True), (8, 8))
    habitat = Provisioning(grid, life, pay=pay, regrowth=rate)
    meal = habitat.meal
    sensor = (
        Outflow(grid, meal.stores, life.transfer)
        if account
        else Tips(grid, meal.stores)
    )
    body = Growth(1.2 * circle(4), meal.food, life, anchored=True)
    gain = torch.zeros(1, life.slots)
    gain[0, 0] = float(learn)
    genome = FounderGenome(
        b.genes(0), {"plasticity": gain, "marker": torch.zeros_like(gain)}
    )
    controller = Practice(
        model,
        (12.0, 12.0),
        b.RULE,
        gain_gene="plasticity",
        outflow_key="outflow" if account else None,
    )
    return Engine(
        habitat,
        {b.GROUP: Organism(life.slots, sensor, controller, body, genome)},
        debug=debug,
    )


def monitor(sim):
    life = sim.habitat.life
    rate = sim.habitat.regrowth
    pay = sim.habitat.pay

    def observe(before, step):
        prior = before.groups[b.GROUP]
        pop = step.state.groups[b.GROUP]
        record = step.records[b.GROUP]
        active = prior.alive
        age = prior.age + 1
        data = record.events
        amount, damage = data["received"], data["damage"]
        e, t = stores(prior.body).unbind(-1)
        # Reconstruct the full pre-transfer stores independently of eligibility.
        final = torch.stack(
            ((e + amount - 2).clamp(0, 12), (t + 1 - damage).clamp(0, 12)), -1
        )
        starved, hurt = final.eq(0).unbind(-1)
        expires = active & ~starved & ~hurt & (age >= prior.body["lifespan"])
        survive = active & ~starved & ~hurt & ~expires
        eligible = survive & (age >= life.mature) & final.ge(life.threshold).all(-1)
        paid = eligible if pay else torch.zeros_like(eligible)
        expected = (final - life.transfer * paid[..., None]) * survive[..., None]
        change = record.signals["sensitivity"].ne(0).any(-1)
        opened = record.actions["intake"]
        invalid = (
            (pop.alive != survive)
            | (data["expired"] != expires)
            | (pop.body["paid"] != paid)
            | (data["eligible"] != eligible)
            | ((stores(pop.body) - expected).abs().amax(-1) > 1e-5)
            | (change & ((age <= 2) | prior.genes["plasticity"].eq(0)))
            | ((amount > 0) != opened.ne(0))
            | ((damage != amount) & damage.ne(0))
            | (pop.alive & (pop.uid != prior.uid))
            | record.newborn
        )
        stock = before.fields["stock"].double().flatten(1).sum(1)
        left = stock - amount.double().sum(1)
        new = step.state.fields["stock"].double().flatten(1).sum(1)
        residual = (new - left - rate * (320 - left)).abs()
        bad = invalid.any(1) | (residual > 6e-5)
        # Pack focal events, including the terminal decision. Only 255 is empty.
        death = starved.long() + 2 * hurt.long() + 4 * expires.long()
        code = opened + 8 * eligible.long() + 16 * paid.long() + 32 * death
        focal = torch.where(active[:, 0], code[:, 0], 255)
        return torch.stack(
            (
                focal,
                amount[:, 0],
                damage[:, 0],
                change[:, 0],
                amount[:, 1:].double().sum(1),
                paid[:, 1:].sum(1),
                active[:, 1:].sum(1),
                bad,
            ),
            -1,
        )

    return observe


@torch.inference_mode()
def run(sim, seed, design=DESIGN, *, block=b.BLOCK, capture=0):
    state = sim.start(design.worlds, seed=seed)
    start = state.groups[b.GROUP]
    if (
        not start.alive[:, 0].all()
        or not start.size.eq(sim.habitat.life.founders).all()
    ):
        raise ValueError("Focal body missing or wrong number of competitors")
    rows = []
    final = start
    for after, trace in trace_blocks(
        sim, state, design.ticks[-1], monitor(sim), block=block, capture=capture
    ):
        final = after.groups[b.GROUP]
        rows.append(trace)
    if final.alive.any() or not torch.equal(final.next_id, start.next_id):
        raise ValueError(
            "Expected no residents past the maximum age or new individuals"
        )
    raw = torch.cat(rows).cpu()
    if not raw.isfinite().all() or raw[..., -1].any():
        raise ValueError("Invalid contact, survival, payment, learning or stock")
    values = raw[..., 1:-1].sum(0)
    code = bytes(raw[..., 0].to(torch.uint8).T.flatten().tolist())
    return {
        "events": base64.b64encode(code).decode("ascii"),
        "lifespan": start.body["lifespan"][:, 0].tolist(),
        **{k: x.tolist() for k, x in zip(COLUMNS, values.unbind(-1), strict=True)},
    }


def inspect(row, case, life=LIFE, design=DESIGN):
    n, horizon = design.worlds, design.ticks[-1]
    if set(row) != {"events", "lifespan", *COLUMNS}:
        raise ValueError("Incomplete physical measurements")
    raw = bytearray(base64.b64decode(row["events"], validate=True))
    if len(raw) != n * horizon:
        raise ValueError("Require a fixed duration for every focal history")
    code = torch.frombuffer(raw, dtype=torch.uint8).view(n, horizon).long()
    present = code != 255
    time = torch.arange(1, horizon + 1)[None, :]
    action = code % 8
    free = present & (code & 8 != 0)
    paid = present & (code & 16 != 0)
    death = torch.where(present, code // 32, 0)
    count = present.sum(1)
    lifespan = torch.tensor(row["lifespan"], dtype=torch.double)
    x = {k: torch.tensor(row[k], dtype=torch.double) for k in COLUMNS}
    pay, learn, _ = CASES[case]
    if (
        any(
            y.shape != (n,) or not y.isfinite().all() or (y < 0).any()
            for y in [*x.values(), lifespan]
        )
        or any(
            not torch.equal(y, y.round())
            for y in (
                lifespan,
                x["adapted"],
                x["neighbor_decisions"],
                x["neighbor_payments"],
            )
        )
        or (lifespan < life.youngest).any()
        or (lifespan > life.oldest).any()
        or (count < 1).any()
        or (count > lifespan).any()
        or not torch.equal(present, time <= count[:, None])
        or not torch.equal(death > 0, time == count[:, None])
        or (death > 4).any()
        or ((death == 4) & (time != lifespan[:, None])).any()
        or (action[present] > 4).any()
        or (free & ((death > 0) | (time < life.mature))).any()
        or not torch.equal(paid, free if pay else torch.zeros_like(free))
        or (x["adapted"] > (count - 2).clamp_min(0)).any()
        or (not learn and x["adapted"].any())
        or (x["neighbor_decisions"] < life.founders - 1).any()
        or (x["neighbor_decisions"] > (life.founders - 1) * life.oldest).any()
        or (x["neighbor_payments"] > x["neighbor_decisions"]).any()
        or (not pay and x["neighbor_payments"].any())
        or (x["neighbor_food"] > 5 * x["neighbor_decisions"] + 1e-4).any()
    ):
        raise ValueError("Invalid focal life, opportunity or competitor totals")
    meals = ((action > 0) & present).sum(1)
    if (
        (x["damage"] > x["food"] + 1e-5).any()
        or (x["food"] > 5 * meals + 1e-5).any()
        or not torch.equal(x["food"] > 0, meals > 0)
        or (
            x["food"] + life.initial + 1e-4
            < 2 * (count - 1) + life.transfer * paid.sum(1)
        ).any()
    ):
        raise ValueError("Invalid nutrition or endowments")
    x.update(
        {
            "lifetime": (count - 1).double(),
            "meals": meals.double(),
            "payments": paid.sum(1).double(),
            "first": free.any(1).double(),
            "again": (paid.sum(1) - 1).clamp_min(0).double(),
            **{key: (death == j).any(1).double() for j, key in enumerate(DEATHS, 1)},
        }
    )
    return x, code


def compare(data, life=LIFE, design=DESIGN):
    if set(data) != set(CASES):
        raise ValueError("Require both learning conditions and both controls")
    values, code = {}, {}
    for case, row in data.items():
        values[case], code[case] = inspect(row, case, life, design)
    first = code["fixed"][:, :2]
    for k, events in code.items():
        if data[k]["lifespan"] != data["fixed"]["lifespan"] or not torch.equal(
            first, events[:, :2]
        ):
            raise ValueError("The schedule or opening actions changed")
    # Interventions cannot have acted before the first completed export.
    for a, z in (("learn", "adjust"), ("fixed", "keep_fixed"), ("learn", "keep_learn")):
        paid = (code[a] != 255) & (code[a] & 16 != 0)
        prior = paid.long().cumsum(1) - paid.long()
        match = prior.eq(0)
        if z.startswith("keep") and life.founders > 1:
            # Another resident may pay first, altering later choices and competition.
            match = match & (torch.arange(design.ticks[-1]) < life.mature)
        # Exclude the payment bit alone. The opportunity and action must agree.
        if not torch.equal((code[a] & 239)[match], (code[z] & 239)[match]):
            raise ValueError("The opportunity changed before the intervention")
    result = {}
    for metric in values["fixed"]:
        rows = {k: v[metric] for k, v in values.items()}
        for a, z in (
            ("learn", "fixed"),
            ("adjust", "learn"),
            ("adjust", "fixed"),
            ("keep_learn", "keep_fixed"),
            ("learn", "keep_learn"),
            ("fixed", "keep_fixed"),
        ):
            rows[a + "-" + z] = rows[a] - rows[z]
        rows["payment_interaction"] = (
            rows["learn-fixed"] - rows["keep_learn-keep_fixed"]
        )
        for key, row in rows.items():
            result[key + "." + metric] = row.mean().view(1)
    return result


def contrasts(values):
    if set(values) != set(ARMS):
        raise ValueError("Use the same transfers in every environment")
    out = {a + "." + key: x for a, row in values.items() for key, x in row.items()}
    for mode in b.MODES:
        for supply in RATES:
            name = f"{mode}.{supply}."
            for k in (
                "learn-fixed.payments",
                "learn-fixed.first",
                "learn-fixed.again",
                "learn-fixed.lifetime",
                "keep_learn-keep_fixed.lifetime",
                "adjust-learn.payments",
                "adjust-learn.lifetime",
            ):
                out[name + "shared-alone." + k] = (
                    out[name + "shared." + k] - out[name + "alone." + k]
                )
        for density in DENSITIES:
            for k in (
                "learn-fixed.payments",
                "learn-fixed.lifetime",
                "keep_learn-keep_fixed.lifetime",
            ):
                for supply in ("scarce", "enough"):
                    out[f"{mode}.{supply}-usual.{density}." + k] = (
                        out[f"{mode}.{supply}.{density}." + k]
                        - out[f"{mode}.usual.{density}." + k]
                    )
    return out


def trial(
    seed,
    arm,
    out,
    *,
    root=b.ROOT,
    extra=p.EXTRA,
    design=DESIGN,
    life=LIFE,
    block=b.BLOCK,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
):
    if (
        arm not in ARMS
        or seed not in ORDER
        or sum((audit, reproduce, resume)) > 1
        or life.oldest != design.ticks[-1]
        or life.slots < 2
        or life.mature < 3
    ):
        raise ValueError(
            "Use a full lifetime, compatible controls and one archive operation"
        )
    mode, supply, crowd = arm.split(".")
    life = replace(life, founders=1 if crowd == "alone" else life.slots)
    folder = extra if seed in b.h.EXTRA else root
    path = out / f"{arm}-{seed}.json.gz"
    settings = {
        "arm": arm,
        "fit": seed,
        "life": asdict(life),
        "rate": RATES[supply],
        "rule": asdict(b.RULE),
        "seed": design.first + p.SEEDS.index(seed),
        "worlds": design.worlds,
        "block": block,
        "source": hashlib.sha256(
            (folder / f"{mode}-{seed}.json.gz").read_bytes()
        ).hexdigest(),
    }
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != settings or (
            not audit and saved["device"] != str(device)
        ):
            raise ValueError("Changed control, training source or test setting")
        data = saved["cases"]
    if not reuse or reproduce:
        model = b.h.read(folder, mode, seed)
        raw = {}
        for case in CASES:
            model_engine = engine(model, life, RATES[supply], case).to(device)
            raw[case] = run(
                model_engine, settings["seed"], design, block=block, capture=capture
            )
        if reproduce and data != raw:
            raise ValueError("New physical or behavioral outcomes on replay")
        data = raw
    result = compare(data, life, design)
    # The first focal choice depends only on the initial scene and private state.
    start = base64.b64decode(data["fixed"]["events"])[:: life.oldest]
    prefix = (start, data["fixed"]["lifespan"])
    if not reuse:
        save(
            path,
            {
                "settings": settings,
                "cases": data,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return result, prefix


def study(out=OUT, *, seeds=ORDER, arms=ARMS, repeats=32768, **kwargs):
    if any(
        not a or len(a) != len(set(a)) or set(a) - set(z)
        for a, z in ((seeds, ORDER), (arms, ARMS))
    ):
        raise ValueError("Select distinct fits and known habitats")
    fits = {}
    for seed in seeds:
        outcomes = {}
        starts = {}
        for arm in arms:
            t = monotonic()
            metrics, first = trial(seed, arm, out, **kwargs)
            mode = arm.split(".")[0]
            # Different resource shares can change first-step survival.
            commands = bytes(v & 7 for v in first[0]), first[1]
            if starts.setdefault(mode, commands) != commands:
                raise ValueError(
                    "The starting body or first decision changed across populations"
                )
            outcomes[arm] = metrics
            print(
                seed,
                arm,
                *(
                    f"{key}={float(metrics[key]):.5f}"
                    for key in (
                        "learn-fixed.payments",
                        "learn-fixed.lifetime",
                        "keep_learn-keep_fixed.lifetime",
                        "adjust-learn.payments",
                    )
                ),
                "seconds",
                round(monotonic() - t, 1),
                flush=True,
            )
        if set(arms) == set(ARMS):
            fits[seed] = contrasts(outcomes)
    if set(fits) == set(ORDER):
        result = paired_blocks(
            fits,
            ORDER,
            development=len(DEVELOPMENT),
            seed=BOOT,
            repeats=repeats,
            chunk=192,
        )
        path = out / "summary.json"
        if kwargs.get("reproduce") or kwargs.get("audit"):
            if load(path) != result:
                raise ValueError("Changed transfer or lifetime estimates")
        else:
            save(path, result)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=b.ROOT)
    parser.add_argument("--extra", type=Path, default=p.EXTRA)
    parser.add_argument("--seeds", nargs="+", type=int, choices=ORDER, default=ORDER)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    flags = parser.add_mutually_exclusive_group()
    for mode in ("resume", "audit", "reproduce"):
        flags.add_argument("--" + mode, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
