"""Measure the consequences of returning to a previously harvested cell."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import roaming as r
from alife.experiments.archive import load, save

OUT = Path("runs/depletion")
DEFAULT = r.Design(first=190101)
BOOT = 190201
RATES = (0.125, 0.25, 0.375, 0.4, 0.425, 0.5, 0.75, 1.0)
PAIR = (0.25, 0.5)
MOTORS = ("anchor", "stride")
ARMS = {"intact": "immediate", "blocked": "immediate_blocked"}
FLOWS = {"still": RATES, "flow": PAIR}
PRIMARY = "still.anchor-stride.change.lifetime"
METRICS = (
    "lifetime",
    "survivors",
    "food",
    "damage",
    "attempts",
    "starved",
    "injury",
    "both",
    "small",
    "repeat",
    "cell",
    "tip",
    "cell_death",
    "tip_death",
)


def returning(command, site, amount, damage, starved):
    """Each row is one time step. A wait or an injurious meal breaks both runs."""
    positive = amount > 0
    safe = positive & (damage == 0)
    repeat = positive[1:] & positive[:-1] & (site[1:] == site[:-1])
    counts = {"small": (positive & (amount < 2)).sum(), "repeat": repeat.sum()}
    for name, address in (("cell", site), ("tip", command)):
        if len(command) < 4:
            counts[name] = counts[name + "_death"] = positive.new_zeros(
                (), dtype=torch.long
            )
            continue
        window = address.unfold(0, 4, 1)
        run = safe.unfold(0, 4, 1).all(-1) & (window == window[..., :1]).all(-1)
        counts[name] = run.any(0).sum()
        counts[name + "_death"] = (run & starved[3:]).any(0).sum()
    return counts


def matched(reference, command, amount):
    """Compare each individual through the decision that first changes intake."""
    other, received = reference
    same = (received == amount).long().cumprod(0).bool()
    before = torch.cat((torch.ones_like(same[:1]), same[:-1]))
    if ((other != command) & before).any():
        raise ValueError("Choice changed before an intake difference")


def sample(sim, motor, arm, design, options, *, saved=None):
    if saved is not None and len(saved) != design.batches:
        raise ValueError("Incomplete physical records")
    rows, history, actions = [], [], []
    for i in range(design.batches):
        trace = []
        row = r.sample(
            sim,
            motor,
            arm,
            design.first + i,
            design,
            trace=trace,
            saved=None if saved is None else saved[i],
            **options,
        )
        actions.append(r.decode(row["commands"], design, motor))
        history.append(tuple(torch.stack(x) for x in zip(*trace, strict=True)))
        rows.append(row)
    action = torch.cat(actions, 1)
    events = tuple(torch.cat(x, 1) for x in zip(*history, strict=True))
    counts = returning(action, *events)
    metrics = r.inspect(rows, motor, design)
    n = design.batches * design.worlds
    metrics.update({k: x.double().view(1) / n for k, x in counts.items()})
    return rows, (action, events[1]), {k: metrics[k] for k in METRICS}


def contrasts(data):
    """Return whole curves and signed, paired changes at the two reference rates."""
    result = {}
    for flow, rates in FLOWS.items():
        for key in METRICS:
            changes = {}
            for motor in MOTORS:
                curves = {
                    arm: torch.cat(
                        [data[flow, motor, arm, rate][key] for rate in rates]
                    )
                    for arm in ARMS
                }
                curves["recall"] = curves["intact"] - curves["blocked"]
                lo, hi = [rates.index(x) for x in PAIR]
                changes[motor] = (curves["recall"][hi] - curves["recall"][lo]).view(1)
                curves["change"] = changes[motor]
                for kind, value in curves.items():
                    result[f"{flow}.{motor}.{kind}.{key}"] = value
            result[f"{flow}.anchor-stride.change.{key}"] = (
                changes["anchor"] - changes["stride"]
            )
    for key in METRICS:
        for motor in (*MOTORS, "anchor-stride"):
            name = f"{motor}.change.{key}"
            result["still-flow." + name] = (
                result["still." + name] - result["flow." + name]
            )
    return result


def summarize(fits, *, repeats=32768, development=2):
    if set(fits) != set(r.SEEDS):
        raise ValueError("Need all eight sets of trained weights")
    values = {k: torch.stack([fits[s][k] for s in r.SEEDS]) for k in fits[r.SEEDS[0]]}
    estimates = {}
    keys = list(values)
    for i in range(0, len(keys), 64):
        block = {k: values[k][development:] for k in keys[i : i + 64]}
        summary = paired_curves(block, seed=BOOT, repeats=repeats)
        estimates.update(summary.pop("estimates"))
    return {
        "seeds": list(r.SEEDS),
        "development": list(r.SEEDS[:development]),
        "rates": {k: list(v) for k, v in FLOWS.items()},
        "fits": {k: x.tolist() for k, x in values.items()},
        "estimates": estimates,
        **summary,
    }


def trial(root, out, seed, design, *, resume=False, audit=False, reproduce=False):
    path = out / f"{seed}.json.gz"
    cfg = {
        "base": r.metadata(root, seed, "immediate", design),
        "rates": {k: list(v) for k, v in FLOWS.items()},
        "shift": [1, 0],
        "motors": list(MOTORS),
        "arms": ARMS,
        "metrics": list(METRICS),
        "design": asdict(design),
    }
    reuse = audit or reproduce or (resume and path.exists())
    model = r.h.read(root, "immediate", seed)
    if reuse:
        archive = load(path)
        if archive["settings"] != cfg:
            raise ValueError("Changed source, world or intervention")
    observations, records = {}, {}
    first = None
    for motor in MOTORS:
        for kind, arm in ARMS.items():
            reference = None
            stationary = {}
            for flow, rates in FLOWS.items():
                for rate in rates:
                    options = {"regrowth": rate, "transport": flow == "flow"}
                    sim = r.engine(model, motor, arm, **options)
                    name = f"{flow}.{motor}.{kind}.{rate:g}"
                    saved = None
                    if reuse and not reproduce:
                        saved = archive["records"][name]
                    rows, pair, metrics = sample(
                        sim, motor, arm, design, options, saved=saved
                    )
                    if first is not None and not torch.equal(first, pair[0][0]):
                        raise ValueError("First decisions should agree")
                    first = pair[0][0]
                    if reference is not None:
                        matched(reference, *pair)
                    else:
                        reference = pair
                    if rate in PAIR:
                        if flow == "still":
                            stationary[rate] = pair
                        else:
                            matched(stationary[rate], *pair)
                    records[name] = rows
                    observations[flow, motor, kind, rate] = metrics
    result = {"settings": cfg, "records": records}
    if reuse:
        if result != archive:
            raise ValueError("Archive disagrees with physical replay")
    else:
        save(path, result)
    return contrasts(observations)


def check_extension(short, long, design, extended):
    """Check the whole physical prefix, including commands for bodies now dead."""
    if (
        short["settings"]
        != {
            **long["settings"],
            "design": asdict(design),
            "base": {**long["settings"]["base"], "design": asdict(design)},
        }
        or replace(extended, steps=design.steps) != design
        or extended.steps <= design.steps
    ):
        raise ValueError("Only the duration can change in the extended run")
    if short["records"].keys() != long["records"].keys():
        raise ValueError("Changed conditions in the extended run")
    for name, rows in short["records"].items():
        motor = name.split(".")[1]
        for a, b in zip(rows, long["records"][name], strict=True):
            x = r.decode(a["commands"], design, motor)
            y = r.decode(b["commands"], extended, motor)
            if (
                not torch.equal(x, y[: design.steps])
                or a["counts"] != b["counts"][: design.steps]
            ):
                raise ValueError("Extended run differs before the original endpoint")


def study(
    out=OUT,
    *,
    root=r.ROOT,
    seeds=r.SEEDS,
    design=DEFAULT,
    repeats=32768,
    resume=False,
    audit=False,
    reproduce=False,
    extend=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(r.SEEDS)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Use distinct known fits and a single archive operation")
    original = design
    if extend:
        design = replace(design, steps=4 * design.steps)
        out = out / "extended"
    fits = {}
    for seed in seeds:
        t = monotonic()
        x = trial(
            root, out, seed, design, resume=resume, audit=audit, reproduce=reproduce
        )
        if extend:
            name = f"{seed}.json.gz"
            check_extension(load(out.parent / name), load(out / name), original, design)
        fits[seed] = x
        print(
            seed,
            PRIMARY,
            round(x[PRIMARY].item(), 5),
            "anchored",
            [round(v, 3) for v in x["still.anchor.recall.lifetime"].tolist()],
            "seconds",
            round(monotonic() - t, 1),
            flush=True,
        )
    if set(fits) == set(r.SEEDS):
        result = summarize(fits, repeats=repeats, development=3 if extend else 2)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != result:
                raise ValueError("Changed estimates")
        else:
            save(path, result)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=r.ROOT)
    parser.add_argument(
        "--extend",
        action="store_true",
        help="Follow the same lives for four times as long",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=r.SEEDS, default=r.SEEDS
    )
    group = parser.add_mutually_exclusive_group()
    for operation in ("audit", "reproduce", "resume"):
        group.add_argument("--" + operation, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
