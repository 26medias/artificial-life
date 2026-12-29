"""Change the end of a guided route before the same two-site return test."""

from __future__ import annotations

import argparse
import hashlib
import random
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis import sites as a
from alife.analysis.estimates import paired_blocks
from alife.analysis.measurements import encode
from alife.experiments import sites as study
from alife.experiments.archive import load, save
from alife.probes import sites as p

ROUTES = ("forward", "reverse", "side")
OUT = Path("runs/sites/approaches")


def variations(test, rng):
    if (
        test.dimension != 2
        or test.sites[0] != p.along(test.motors[test.guide[-1]], 2)
        or test.sites[1] != p.along(test.sites[0], -1)
    ):
        raise ValueError("Start from opposite sites on a plane")
    motors = test.motors
    f = test.guide[-1]
    back = motors.index(p.along(motors[f], -1))
    s = rng.choice([i for i in range(4) if i not in (f, back)])
    other = motors.index(p.along(motors[s], -1))
    prefix = test.guide[:-2]
    routes = {
        "forward": (back, f, f, f),
        "reverse": (f, f, f, back),
        "side": (s, f, f, other),
    }
    # All three paths have two extra steps, and every draw at a given
    # absolute tick is shared. The final movement is sensed at release.
    extra = replace(
        test,
        noise=test.noise
        + tuple(tuple(0.02 * rng.gauss(0, 1) for _ in range(2)) for _ in range(2)),
        texture=test.texture
        + tuple(tuple(0.035 * rng.gauss(0, 1) for _ in range(12)) for _ in range(2)),
        draws=test.draws
        + tuple(tuple(rng.random() for _ in range(4)) for _ in range(2)),
    )
    for route in routes.values():
        if any(sum(motors[k][j] for k in route) != test.sites[0][j] for j in (0, 1)):
            raise ValueError("Changed release location")
    return {key: replace(extra, guide=prefix + steps) for key, steps in routes.items()}


def approach(seed, count):
    rng = random.Random(seed)
    cases = [variations(p.draw(rng), rng) for _ in range(count)]
    return {name: [c[name] for c in cases] for name in ROUTES}


def repeat(trials):
    """Keep executing the final command without reading any sensory information."""
    commands = torch.tensor([[t.guide[-1]] * p.MOVES for t in trials])
    return encode(commands.expand(4, -1, -1))


def verify(trials, records, independent=False):
    if records.get("repeat") != repeat(trials):
        raise ValueError("Lost continued-motion reference")
    data = {k: v for k, v in records.items() if k != "repeat"}
    kwargs = {"independent": independent, "locations": True}
    row = a.inspect(trials, data, **kwargs)
    # Check the independent geometry for the last-command control as well.
    code = a.decode(records["repeat"], torch.Size((4, len(trials), p.MOVES)))
    who = a.arrivals(trials, code)
    if independent and any(
        t.arrival(path) != k
        for t, path, k in zip(trials, code[0].tolist(), who[0].tolist(), strict=True)
    ):
        raise ValueError("Control arrival geometry disagrees")
    for name, value in a.outcomes(who).items():
        row["repeat." + name] = [value]
    row["repeat.first_site"] = [float((who == 0).double().mean())]
    row["repeat.second_site"] = [float((who == 1).double().mean())]
    return row


def experiment(
    seed,
    *,
    out=OUT,
    root=study.ROOT,
    policies=study.h.e.POLICIES,
    baseline=study.h.e.prior.POLICIES,
    count=study.COUNT,
    audit=False,
    reproduce=False,
    resume=False,
):
    if sum((audit, reproduce, resume)) > 1:
        raise ValueError("Use one archive operation")
    cfg = study.settings(seed, root, policies, baseline, count)
    cfg["bodies"] = {"plane": seed + 720000}
    cfg["routes"] = list(ROUTES)
    path = out / f"{seed}.json.gz"
    existing = audit or reproduce or (resume and path.exists())
    if existing:
        old = load(path)
        if old["settings"] != cfg or set(old["tests"]) != set(ROUTES):
            raise ValueError("Different test configuration")
    if not existing or reproduce:
        _, (eye, nets) = study.h.experiment(policies, baseline).read(root, seed)
    result = {}
    tests = {}
    for name, trials in approach(seed + 720000, count).items():
        stamp = hashlib.sha256(repr(trials).encode()).hexdigest()
        if existing:
            record = old["tests"][name]
            if record["host"] != stamp:
                raise ValueError("Changed route")
            data = record["commands"]
        if not existing or reproduce:
            fresh = a.Batch(trials).measure(eye, nets)
            for mode in p.MODES:
                fresh[mode] = a.reference(trials, mode)
            fresh["repeat"] = repeat(trials)
            if reproduce and data != fresh:
                raise ValueError("An action changed")
            data = fresh
        row = verify(trials, data, audit)
        tests[name] = {"host": stamp, "commands": data}
        result.update({f"{name}.{k}": v for k, v in row.items()})
    if not existing:
        save(path, {"settings": cfg, "tests": tests, "torch": str(torch.__version__)})
    print(
        seed,
        *[f"{k}={result[k + '.fixed.intact.first_site'][0]:.5f}" for k in ROUTES],
        flush=True,
    )
    return result


def run(*, seeds=study.SEEDS, out=OUT, **options):
    if not seeds or len(seeds) != len(set(seeds)) or set(seeds) - set(study.SEEDS):
        raise ValueError("Choose distinct fits")
    fits = {k: experiment(k, out=out, **options) for k in seeds}
    if set(seeds) == set(study.SEEDS):
        data = paired_blocks(fits, study.SEEDS, development=1, seed=study.BOOT)
        path = out / "summary.json"
        if options.get("audit") or options.get("reproduce"):
            if load(path) != data:
                raise ValueError("Different estimates")
        else:
            save(path, data)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--policies", type=Path, default=study.h.e.POLICIES)
    parser.add_argument("--baseline", type=Path, default=study.h.e.prior.POLICIES)
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=study.SEEDS, default=study.SEEDS
    )
    op = parser.add_mutually_exclusive_group()
    for mode in ("audit", "reproduce", "resume"):
        op.add_argument("--" + mode, action="store_true")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
