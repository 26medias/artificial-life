"""Compete inherited reinforcement coefficients against matched changes."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import cohorts, lineages
from alife.analysis.estimates import paired_blocks
from alife.core import RandomStream
from alife.experiments import brood as b
from alife.experiments import plasticity as p
from alife.experiments import valuation as v
from alife.experiments.archive import load, save
from alife.habitats.roaming import stores
from alife.learning.segments import rollout

SOURCE = Path("results/valuation/populations")
OUT = Path("runs/lineage-test")
SEEDS = v.SEEDS
FIRST_DONOR = 201101
FIRST_GROUND = 202101
BOOT = 201201
TICKS = (64, 128, 256, 512)
VARIANTS = ("same", "no_export", "no_integrity", "matched", "no_fuel", "no_update")
BODIES = ("anchor", "stride")
ARMS = tuple(f"{m}.{body}.{op}" for m in b.MODES for body in BODIES for op in VARIANTS)
PRIMARY = "immediate.anchor.no_export.advantage"
PRIMARY_ARMS = ("immediate.anchor.same", "immediate.anchor.no_export")
COLUMNS = ("births", "deaths", "decisions", "intake", "damage", "living")


def sample_survivors(row, seed, life=b.LIFE, *, survey=v.SURVEY):
    """Uniformly sample two donors from each source that has living bodies."""
    size = torch.tensor(row["history"]["size"][-1], dtype=torch.long)
    occupied, genes = p.endpoints(row["endpoint"], size, life, survey)
    worlds = occupied.any(1).nonzero().flatten()
    rng = RandomStream(seed, "cpu", "lineage", "donors")
    draws = rng.uniform(len(size), 2)
    selected = cohorts.sample(occupied[worlds], genes[worlds], draws[worlds])
    return worlds, selected.flatten(0, 1).float()


def alter(original, case):
    if case not in VARIANTS:
        raise ValueError("Unknown inherited change")
    paired = dict(original)
    if case == "matched":
        # The same total transfer X would change both stores by -X/2.
        paired["export"] = original["export"] - 0.5 * original["integrity"]
        paired["integrity"] = torch.zeros_like(original["integrity"])
    elif case != "same":
        remove = v.TRAITS[:3] if case == "no_update" else (case[3:],)
        for key in remove:
            paired[key] = torch.zeros_like(original[key])
    return paired


def engine(brain, body, case, donors, reverse, *, life=b.LIFE, debug=False):
    if body not in BODIES or donors.ndim != 2 or donors.shape[-1] != len(v.TRAITS):
        raise ValueError("Use complete individual genotypes and a defined body")
    original = dict(zip(v.TRAITS, donors.unbind(-1), strict=True))
    genome = lineages.compete(
        original,
        alter(original, case),
        founders=life.founders,
        slots=life.slots,
        reverse=reverse,
    )
    return v.engine(brain, body, "full", life=life, genome=genome, debug=debug)


def observer(sim):
    life = sim.habitat.life
    law = sim.habitat.meal.stores

    def measure(before, step):
        old = before.groups[b.GROUP]
        after = step.state.groups[b.GROUP]
        record = step.records[b.GROUP]
        event = record.events
        _, _, bad = b.counts(before, step)
        bad |= p.newborn_check(after, record.newborn, life)
        bad |= lineages.invalid_inheritance(old, after, record)
        food, damage = event["received"], event["damage"]
        expected, _ = law.settle(stores(old.body), old.alive, food, damage)
        bad |= (event["after"] != expected).any((1, 2))
        final = expected - life.transfer * record.reproduced[..., None]
        changed = (stores(after.body) != final).any(-1)
        bad |= (changed & old.alive & ~record.died).any(1)
        signals = torch.stack(
            (record.reproduced, record.died, old.alive, food, damage), -1
        ).double()
        labels = lineages.members(old)
        totals = (signals.unsqueeze(-2) * labels.unsqueeze(-1)).sum(1)
        return torch.cat((totals.flatten(1), bad[:, None]), -1)

    return measure


@torch.inference_mode()
def follow(sim, worlds, seed, *, ticks=TICKS, block=b.BLOCK, capture=0):
    initial = sim.start(worlds, seed=seed)
    history = []
    for state, totals in rollout(
        sim, initial, ticks, observer(sim), block=block, capture=capture
    ):
        size = lineages.members(state.groups[b.GROUP]).sum(1)
        amounts = totals[:, :-1].reshape(worlds, 2, -1)
        history.append(torch.cat((amounts, size[..., None]), -1))
    if totals[:, -1].any():
        raise ValueError("Invalid payment, life cycle, private reset or transmission")
    return torch.stack(history).cpu()


def inspect(raw, case, draws, *, ticks=TICKS, life=b.LIFE):
    """Reconcile each lineage across time before averaging over positions."""
    if case not in VARIANTS:
        raise ValueError("Use paired donor samples and a defined comparison")
    return compare(raw, draws, identical=case == "same", ticks=ticks, life=life)


def compare(raw, draws, *, identical=False, ticks=TICKS, life=b.LIFE):
    """Check reciprocal assignments, then weight each contributing world equally."""
    if draws < 0 or draws % 2:
        raise ValueError("Use paired donor samples")
    expected = (2, len(ticks), draws, 2, len(COLUMNS))
    x = torch.as_tensor(raw, dtype=torch.float64)
    if draws == 0:
        if raw != []:
            raise ValueError("A vacant population supplied a competition")
        x = x.reshape(expected)
    if x.shape != expected or not x.isfinite().all() or (x < 0).any():
        raise ValueError("Missing or invalid lineage histories")
    if identical and not x[0].equal(x[1].flip(2)):
        raise ValueError("Swapping an inert lineage label changed a history")
    delta = x.diff(dim=1, prepend=torch.zeros_like(x[:, :1]))
    if (delta[..., :-1] < 0).any() or not x[..., [0, 1, 2, 5]].eq(
        x[..., [0, 1, 2, 5]].round()
    ).all():
        raise ValueError("Invalid cumulative event counts")
    births, deaths, choices, food, damage, _ = delta.unbind(-1)
    size = x[..., -1]
    prior = torch.cat(
        (torch.full_like(size[:, :1], life.founders // 2), size[:, :-1]), 1
    )
    elapsed = torch.tensor((0, *ticks)).diff()[None, :, None]
    if (
        (prior + births - deaths != size).any()
        or (size.sum(-1) > life.slots).any()
        or (choices < prior).any()
        or ((choices > 0) & (prior == 0)).any()
        or (choices.sum(-1) > elapsed * life.slots).any()
        or (births + deaths > choices).any()
        or (damage > food + 1e-5).any()
        or (food > 5 * choices + 1e-5).any()
    ):
        raise ValueError("Inconsistent family balances, activity or contacts")

    def average(y):
        # Both layouts per sampled donor, two donors per eligible world.
        if not draws:
            return None
        return y.double().unflatten(2, (-1, 2)).mean((0, 2, 3))

    result = {}
    for k, value in zip(COLUMNS, x.unbind(-1), strict=True):
        a, z = value.unbind(-1)
        result["original_" + k] = average(a)
        result["variant_" + k] = average(z)
        result["advantage" if k == "living" else "delta_" + k] = average(a - z)
    present, rival = size.gt(0).unbind(-1)
    for key, condition in (
        ("only_original", present & ~rival),
        ("only_variant", ~present & rival),
        ("both", present & rival),
        ("neither", ~present & ~rival),
    ):
        result[key] = average(condition)
    return result


def source_data(seed, mode, source, root, design=v.DESIGN):
    """Check the source settings and its entire census, including extinctions."""
    arm = f"{mode}.anchor.full"
    v.trial(seed, arm, source, root=root, design=design, audit=True)
    path = source / f"{arm}-{seed}.json.gz"
    sample_seed = FIRST_DONOR + SEEDS.index(seed)
    worlds, donors = sample_survivors(load(path)["results"], sample_seed)
    return {
        "population": hashlib.sha256(path.read_bytes()).hexdigest(),
        "sample_seed": sample_seed,
        "worlds": worlds.tolist(),
        "source_count": design.worlds,
        "donors": donors.tolist(),
    }, donors


def trial(
    seed,
    arm,
    out,
    *,
    root=v.ROOT,
    source=SOURCE,
    ticks=TICKS,
    block=b.BLOCK,
    capture=0,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
    origin=None,
    brain=None,
):
    if arm not in ARMS or seed not in SEEDS or sum((resume, audit, reproduce)) > 1:
        raise ValueError("Use one known treatment and one archive operation")
    mode, body, case = arm.split(".")
    if origin is None:
        origin = source_data(seed, mode, source, root)
    provenance, donors = origin
    path = out / f"{arm}-{seed}.json.gz"
    ground = FIRST_GROUND + SEEDS.index(seed)
    config = {
        "origin": provenance,
        "fit": seed,
        "arm": arm,
        "ticks": list(ticks),
        "block": block,
        "life": asdict(b.LIFE),
        "rate": v.SUPPLY[body],
        "rule": asdict(b.RULE),
        "seed": ground,
        "columns": list(COLUMNS),
    }
    reuse = audit or reproduce or (resume and path.exists())
    if reuse:
        saved = load(path)
        if saved["settings"] != config:
            raise ValueError("Source, cohort or intervention changed")
        records = saved["records"]
    if not reuse or reproduce:
        if brain is None:
            brain = b.h.read(root, mode, seed)
        histories = []
        if len(donors):
            for reverse in (False, True):
                sim = engine(brain, body, case, donors, reverse).to(device)
                data = follow(
                    sim, len(donors), ground, ticks=ticks, block=block, capture=capture
                )
                histories.append(data.tolist())
        if reproduce and records != histories:
            raise ValueError("Lineage outcome changed")
        records = histories
    measurements = inspect(records, case, len(donors), ticks=ticks)
    if not reuse:
        save(
            path,
            {
                "settings": config,
                "records": records,
                "torch": str(torch.__version__),
                "device": str(device),
            },
        )
    return measurements


def summary(fits, ticks=TICKS, *, repeats=32768):
    result = paired_blocks(fits, SEEDS, development=0, seed=BOOT, repeats=repeats)
    result["ticks"] = list(ticks)
    # The first six source studies were available while designing this comparison.
    # Preserve both subsets without dropping any of them from the main estimate.
    sensitivity = {}
    for name, subset in (("early", SEEDS[:6]), ("later", SEEDS[6:])):
        rows = {seed: {PRIMARY: fits[seed][PRIMARY]} for seed in subset}
        sensitivity[name] = paired_blocks(
            rows, subset, development=0, seed=BOOT, repeats=repeats
        )
    result["sensitivity"] = sensitivity
    return result


def study(
    out=OUT,
    *,
    root=v.ROOT,
    source=SOURCE,
    seeds=SEEDS,
    arms=ARMS,
    repeats=32768,
    ticks=TICKS,
    **kwargs,
):
    if any(
        not used or len(used) != len(set(used)) or set(used) - set(allowed)
        for used, allowed in ((seeds, SEEDS), (arms, ARMS))
    ):
        raise ValueError("Use distinct fits and conditions")
    results = {}
    for seed in seeds:
        group, cache = {}, {}
        for arm in arms:
            start = monotonic()
            mode = arm.split(".")[0]
            if mode not in cache:
                cache[mode] = (
                    source_data(seed, mode, source, root),
                    b.h.read(root, mode, seed),
                )
            origin, brain = cache[mode]
            sample = trial(
                seed,
                arm,
                out,
                root=root,
                source=source,
                ticks=ticks,
                origin=origin,
                brain=brain,
                **kwargs,
            )
            key = arm + "."
            group.update({key + k: x for k, x in sample.items()})
            gain = sample["advantage"]
            print(
                seed,
                arm,
                len(origin[0]["worlds"]),
                "sources",
                "net",
                None if gain is None else round(gain[-1].item(), 5),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
        if set(arms) == set(PRIMARY_ARMS):
            results[seed] = group
        elif set(arms) == set(ARMS):
            for mode in b.MODES:
                group[mode + ".coverage"] = [
                    len(cache[mode][0][0]["worlds"]) / v.DESIGN.worlds
                ]
                for case in VARIANTS:
                    for k in ("advantage", "delta_births", "delta_deaths"):
                        a, z = [group[f"{mode}.{body}.{case}.{k}"] for body in BODIES]
                        group[f"{mode}.anchor-stride.{case}.{k}"] = (
                            None if a is None else a - z
                        )
            results[seed] = group
    if set(results) == set(SEEDS):
        path = out / ("summary.json" if set(arms) == set(ARMS) else "pair-summary.json")
        output = summary(results, ticks, repeats=repeats)
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != output:
                raise ValueError("Changed competition summary")
        else:
            save(path, output)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=v.ROOT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    group = parser.add_mutually_exclusive_group()
    for key in ("audit", "reproduce", "resume"):
        group.add_argument("--" + key, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
