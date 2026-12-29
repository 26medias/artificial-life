"""Fresh, paired detours. Never use archived search scores as test cases."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import torch

from alife.experiments import detours as d
from alife.experiments.archive import load, save
from alife.habitats.detour import DEFAULT, MODES

CALIBRATE = (256, 352001)
TEST = (512, 352101)
HORIZON = d.DEFAULT_SEARCH.steps
PROBES = (*MODES[1:], "no_recurrence")
CASES = ("calibration", *d.FIELDS, *PROBES)


def field(name):
    """The side named in upper and lower denotes the remaining short route."""
    n, seed = CALIBRATE if name == "calibration" else TEST
    kind = "pocket" if name == "calibration" else name
    return {k: v.double() for k, v in d.sample(n, seed, kind).items()}


def slab(x, y, dx, dy, blocks, padding):
    """Independent collision test via the time interval inside each slab."""
    lo, hi = 0.0, 1.0
    for j, (p, v) in enumerate(((x, dx), (y, dy))):
        delta = blocks[..., j] - p[..., None]
        margin = blocks[..., j + 2] + padding
        speed = v[..., None]
        static = speed == 0
        safe = speed.masked_fill(static, 1)
        entering = (delta - margin) / safe
        leaving = (delta + margin) / safe
        start = torch.minimum(entering, leaving).masked_fill(static, -torch.inf)
        end = torch.maximum(entering, leaving).masked_fill(static, torch.inf)
        end = end.masked_fill(static & (delta.abs() > margin), -torch.inf)
        if j == 0:
            lo = start.clamp_min(0)
            hi = end.clamp_max(1)
        else:
            lo = torch.maximum(lo, start)
            hi = torch.minimum(hi, end)
    return (lo <= hi).any(-1)


def compact(rows):
    return {
        k: base64.b64encode(bytes(v.byte().tolist())).decode("ascii")
        for k, v in rows.items()
    }


def simulate(batch, weights, *, mode="intact", steps=HORIZON):
    """Record first arrival and side per individual, never a replacement average."""
    if mode not in (*PROBES, "intact") or not 1 <= steps <= 255:
        raise ValueError("Unknown intervention or horizon")
    state = d.initial(batch, weights)
    args = d.constants(batch, weights)
    x, y = state[:2]
    bx, by = batch["wood"][:, 0, :2].T
    fx, fy = batch["meals"][:, 0, :].T
    crossing = torch.zeros_like(x, dtype=torch.int32)
    arrivals = torch.zeros_like(crossing)
    away = torch.zeros_like(crossing)
    blocked = torch.zeros_like(crossing)
    active = torch.ones_like(crossing, dtype=torch.bool)
    wrong = torch.zeros((), dtype=torch.bool)
    for t in range(1, steps + 1):
        x, y = state[:2]
        *state, meal = d.tick(
            *state,
            *args,
            mode="intact" if mode == "no_recurrence" else mode,
            recurrent=mode != "no_recurrence",
        )
        a, b, heading, bump = state[:4]
        # The physical footprint is square. The production code tests three
        # separating axes. This audit instead clips time along the step.
        dx, dy = DEFAULT.pace * heading.cos(), DEFAULT.pace * heading.sin()
        collides = slab(x, y, dx, dy, args[0], DEFAULT.radius)
        wrong |= ((bump.bool() != collides) & active).any()
        wrong |= ((collides & ((a != x) | (b != y))) & active).any()
        wrong |= (
            (~collides & (((a - x - dx).abs() > 1e-10) | ((b - y - dy).abs() > 1e-10)))
            & active
        ).any()
        blocked += active & collides
        before = (x - fx[:, None]).square() + (y - fy[:, None]).square()
        after = (a - fx[:, None]).square() + (b - fy[:, None]).square()
        away += active & (after > before + 1.0e-10)
        first = (crossing == 0) & (a >= bx[:, None]) & active
        crossing = torch.where(first, 1 + (b >= by[:, None]).int(), crossing)
        arrivals += t * (active & meal).int()
        active &= ~meal
    if wrong:
        raise ValueError("Path crossed wood or moved after a blocked step")
    crossing.masked_fill_(active, 0)
    output = {"arrived": arrivals, "side": crossing, "away": away, "blocked": blocked}
    return [
        compact({key: row[:, i] for key, row in output.items()})
        for i in range(len(weights))
    ]


def evaluate(root=d.ROOT, *, seeds=d.PILOT + d.SEEDS, check=False):
    target = root / "trials.json.gz"
    data = {
        "version": 1,
        "horizon": HORIZON,
        "seeds": list(seeds),
        "layouts": {},
        "trials": {},
    }
    sources = []
    keys = []
    for n in seeds:
        for kind in d.MIX:
            datafile = d.fit(root, n, kind, mode="audit")
            sources.append(datafile["weights"])
            key = f"{kind}-{n}"
            data["trials"][key] = {}
            keys.append(key)
    weights = torch.tensor(sources, dtype=torch.float64)
    print("Reconstructed", len(keys), "circuits", flush=True)
    for name in CASES:
        if name in PROBES:
            batch = field("deep")
            mode = name
        else:
            batch = field(name)
            mode = "intact"
            data["layouts"][name] = {k: v.tolist() for k, v in batch.items()}
        results = simulate(batch, weights, mode=mode)
        rates = []
        for key, row in zip(keys, results, strict=True):
            data["trials"][key][name] = row
            record = base64.b64decode(row["arrived"])
            rates.append(1 - record.count(0) / len(record))
        if name == "neither" and any(rates):
            raise ValueError("Impossible route reached a meal")
        print(
            name, *[round(sum(rates[i::2]) / len(seeds), 4) for i in (0, 1)], flush=True
        )
    if check:
        if load(target) != data:
            raise ValueError("Fresh evaluation differs from the archive")
    else:
        save(target, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/detours"))
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        evaluate(opts.root, check=opts.check)
