"""Separate changes in individual steering from mixing networks within a family."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.cohorts import cyclic_groups
from alife.analysis.estimates import paired_curves
from alife.experiments import descent as d
from alife.experiments import evaluate_descent as g
from alife.experiments.archive import load, save

OUT = Path("runs/relatives")
ARMS = ("standing", "mutable", "harmless")
CASES = ("relatives", "copies", "founder")
TESTS = replace(g.TESTS, seed=191101, replicas=d.t.s.LIFE.founders)
BOOT = 191201
PRIMARY = "mutable.relatives-copies.joint"


def assign(arm, founders, record, order, *, design=d.DESIGN, life=d.t.s.LIFE):
    """Use the entire endpoint census to select single-family populations."""
    family, census = d.cohort(record, design, life)
    if arm == "standing":
        present = family >= 0
        original = g.gather(founders, family.clamp_min(0))
        if not torch.equal(original[present], census[present]):
            raise ValueError("A relative lost its founding network before sampling")
    eligible = d.sizes(family, life)[0].eq(1)
    active, slots, samples = g.samples(
        arm, founders, record, order, design=design, life=life
    )
    if (eligible & ~active).any() or not eligible.any():
        raise ValueError("Need a surviving single family")
    original = samples["ancestral"]
    relatives, copies = cyclic_groups(samples["descendants"])
    ancestor = original[:, :1, None].expand_as(relatives)
    if not torch.equal(original[eligible], ancestor[eligible, 0]):
        raise ValueError("Ambiguous founding network")
    if arm == "standing" and not torch.equal(relatives[eligible], ancestor[eligible]):
        raise ValueError("All three groups must agree for an exact copy")
    groups = {"relatives": relatives, "copies": copies, "founder": ancestor}
    return eligible, slots, {k: v.flatten(0, 1) for k, v in groups.items()}


def inspect(arm, rows, eligible, cfg, *, ground=d.GROUND):
    n = int(eligible.sum())
    trials = g.e.p.ARENA.count
    if (
        arm not in ARMS
        or set(rows) != set(CASES)
        or eligible.ndim != 1
        or eligible.dtype != torch.bool
        or not n
        or cfg.worlds != trials * len(eligible)
    ):
        raise ValueError("Need balanced tests of every assignment")
    if arm == "standing" and any(rows[k] != rows["founder"] for k in CASES):
        raise ValueError("Exact copies must agree in every trial")
    measured = replace(cfg, worlds=n * trials)
    results = {k: g.trial_means(rows[k], measured, n, ground=ground) for k in CASES}
    values = {}
    for metric in g.METRICS:
        x = {k: results[k][metric] for k in CASES}
        for a, b in (
            ("relatives", "copies"),
            ("copies", "founder"),
            ("relatives", "founder"),
        ):
            x[a + "-" + b] = x[a] - x[b]
        if not torch.allclose(
            x["relatives-copies"] + x["copies-founder"],
            x["relatives-founder"],
            rtol=0,
            atol=1e-10,
        ):
            raise ValueError("Components did not explain the total change")
        for k, v in x.items():
            values[k + "." + metric] = v.mean().item()
    return {"families": n, "values": values}


def summarize(fits, *, repeats=32768):
    if set(fits) != set(d.SEEDS) or any(set(row) != set(ARMS) for row in fits.values()):
        raise ValueError("Include all selection histories")
    curves = {}
    for arm in ARMS:
        values = [fits[s][arm]["values"] for s in d.SEEDS[1:]]
        for k in values[0]:
            curves[arm + "." + k] = [[v[k]] for v in values]
    return {
        "seeds": list(d.SEEDS),
        "fits": {str(k): v for k, v in fits.items()},
        **paired_curves(curves, seed=BOOT, repeats=repeats),
    }


def trial(
    seed,
    arm,
    out,
    *,
    root=d.OUT,
    source=g.e.p.SOURCE,
    device="cpu",
    design=d.DESIGN,
    life=d.t.s.LIFE,
    ground=d.GROUND,
    tests=TESTS,
    block=d.t.BLOCK,
    audit=False,
    resume=False,
    reproduce=False,
):
    if (
        arm not in ARMS
        or tests.replicas != life.founders
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Use the same number of donors, slots and trials")
    founders, record, _ = d.trial(
        seed,
        arm,
        root,
        source=source,
        design=design,
        life=life,
        ground=ground,
        block=block,
        audit=True,
    )
    order = tests.order + d.SEEDS.index(seed)
    eligible, slots, networks = assign(
        arm, founders, record, order, design=design, life=life
    )
    cfg = tests.config(design, seed)
    hunter = g.e.p.opponent(seed, source)
    base = f"{arm}-{seed}.json.gz"
    path = out / base
    meta = {
        "descent": hashlib.sha256((root / base).read_bytes()).hexdigest(),
        "founders": hashlib.sha256(
            (root / f"founders-{seed}.json.gz").read_bytes()
        ).hexdigest(),
        "order": order,
        "worlds": eligible.nonzero().flatten().tolist(),
        "slots": slots[eligible].tolist(),
        "physical": asdict(cfg),
        "ground": asdict(ground),
        "hunter": hunter.tolist(),
        "arm": arm,
        "cases": list(CASES),
    }
    use = audit or reproduce or (resume and path.exists())
    if use:
        saved = load(path)
        if saved["settings"] != meta:
            raise ValueError(
                "Population, selected donors or test configuration changed"
            )
        rows = saved["results"]
    if not use or reproduce:
        current = {}
        for case, values in networks.items():
            t = monotonic()
            current[case] = g.assay(
                values,
                eligible.repeat_interleave(tests.replicas),
                hunter,
                True,
                cfg,
                ground,
                device,
            )
            if reproduce and rows[case] != current[case]:
                raise ValueError("Recreated trials changed")
            print(seed, arm, case, "seconds", round(monotonic() - t, 1), flush=True)
        rows = current
    result = inspect(arm, rows, eligible, cfg, ground=ground)
    if not use:
        save(
            path,
            {
                "settings": meta,
                "results": rows,
                "device": str(device),
                "torch": str(torch.__version__),
            },
        )
    return result


def study(out=OUT, *, seeds=d.SEEDS, arms=ARMS, repeats=32768, **kwargs):
    if any(
        not keys or set(keys) - set(allowed) or len(keys) != len(set(keys))
        for keys, allowed in ((seeds, d.SEEDS), (arms, ARMS))
    ):
        raise ValueError("Use unique matched hunters and inheritance conditions")
    results = {s: {} for s in seeds}
    for arm in arms:
        for s in seeds:
            row = trial(s, arm, out, **kwargs)
            results[s][arm] = row
            print(
                "verified",
                s,
                arm,
                row["families"],
                *[
                    f"{k}={row['values'][k]:.5f}"
                    for k in (
                        "relatives-copies.joint",
                        "copies-founder.joint",
                        "relatives-copies.ticks",
                    )
                ],
                flush=True,
            )
    if set(seeds) == set(d.SEEDS) and set(arms) == set(ARMS):
        path = out / "summary.json"
        summary = summarize(results, repeats=repeats)
        if kwargs.get("audit") or kwargs.get("reproduce"):
            if load(path) != summary:
                raise ValueError("Changed estimates")
        else:
            save(path, summary)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=d.OUT)
    parser.add_argument("--source", type=Path, default=g.e.p.SOURCE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=d.SEEDS, default=d.SEEDS
    )
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("audit", "reproduce", "resume"):
        mode.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
