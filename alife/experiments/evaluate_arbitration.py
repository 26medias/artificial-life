"""Evaluate regulation against fixed weights and a separate calibration per habitat."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from math import sqrt
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import arbitration as a
from alife.experiments.archive import load, save


@dataclass(frozen=True)
class Design:
    single: int = 4096
    communities: int = 256
    seed: int = 174301

    def __post_init__(self):
        if any(
            type(i) is not int or i < 4 or i % 4
            for i in (self.single, self.communities)
        ):
            raise ValueError("Use positive whole multiples of four worlds")


DEFAULT = Design()
BOOT = 174701
GATES = Path("runs/arbitration")
MAIN = ("sparse", "crowded")
WORLDS = (*MAIN, "drift", "reversal")
FIXED = {
    "plain": 0.0,
    "quarter": 0.25,
    "half": 0.5,
    "three_quarters": 0.75,
    "full": 1.0,
}
COUNTS = ("alive", "gain", "harm", "effort", "births", "deaths")
MOMENTS = (
    "weight",
    "weight_squared",
    "disagreement",
    "influence",
    "proposed_full",
    "proposed_plain",
)
BLOCK = 12


def arms(case):
    controls = tuple(FIXED) if case in MAIN else ("plain", "full")
    return (*a.MODES, *controls, "calibrated")


def schedule(case, seed, design=DEFAULT, *, calibrate=False):
    if case not in WORLDS or (calibrate and case not in MAIN):
        raise ValueError("Unknown evaluation or calibration")
    index = design.seed + a.SEEDS.index(seed) + 200 * int(calibrate)
    if case == "crowded":
        return index + 100, design.communities // (4 if calibrate else 1)
    return index, design.single // (4 if calibrate else 1)


def assemble(brain, case):
    if case not in WORLDS:
        raise ValueError("Unknown habitat")
    if case == "crowded":
        return a.crowded(brain), a.d.GROUP
    t = replace(a.SOLO, aim=case != "drift", reverse=case == "reversal")
    return a.sparse(brain, task=t), a.SINGLE


def counts(record):
    return (
        torch.stack(
            (
                record.uid >= 0,
                *record.events["touch"].unbind(-1),
                record.events["effort"],
                record.newborn,
                record.died,
            ),
            -1,
        )
        .long()
        .sum(1)
    )


def moments(record):
    w = record.signals["weight"].double()
    full, plain, tv = record.signals["features"][..., -3:].double().unbind(-1)
    return torch.stack((w, w.square(), tv, tv * w, full, plain), -1).sum((0, 1))


def daylight(engine, group, worlds, index):
    state = engine.start(worlds, seed=index)
    total = 0
    different = []
    for _ in range(a.d.LIGHT.day):
        step = engine(state)
        record = step.records[group]
        different.append(record.signals["features"][..., -1].ne(0).any())
        total += counts(record)
        state = step.state
    if torch.stack(different).any():
        raise ValueError("The policies disagree in daylight")
    return state, total


def compare(left, right, group):
    """Exclude the gates' own states. Both motor states and the world must match."""

    def physical(state):
        data = state.tensors()
        pop = data["groups"][group]
        pop["memory"] = {
            k: v for k, v in pop["memory"].items() if not k.startswith("g.")
        }
        return data

    torch.testing.assert_close(physical(left), physical(right), atol=0, rtol=0)


def night(engine, group, state, weight=None):
    brain = engine.groups[group].controller
    old = brain.fixed
    brain.fixed = weight
    try:
        blocks = []
        for _ in range(a.d.LIGHT.night // BLOCK):
            series = []
            for _ in range(BLOCK):
                step = engine(state)
                r = step.records[group]
                series.append((counts(r), moments(r)))
                state = step.state
            n = torch.stack([x for x, _ in series]).sum(0)
            m = torch.stack([y for _, y in series]).sum(0)
            blocks.append((n, m))
        sizes = state.groups[group].size
        return {
            "worlds": sum(n for n, _ in blocks).tolist(),
            "remaining": sizes.tolist(),
            "counts": torch.stack([n.sum(0) for n, _ in blocks]).tolist(),
            "moments": torch.stack([m for _, m in blocks]).tolist(),
        }
    finally:
        brain.fixed = old


@torch.inference_mode()
def measure(models, case, seed, design=DEFAULT, *, weight=None):
    calibration = weight is None
    index, n = schedule(case, seed, design, calibrate=calibration)
    if not calibration and not 0 <= weight <= 1:
        raise ValueError("Invalid calibrated weight")
    day_states = {}
    results = {}
    devices = {next(brain.parameters()).device for brain in models.values()}
    if len(devices) != 1:
        raise ValueError("Use one backend for both controllers")
    device = devices.pop()
    for mode in ("pool",) if calibration else a.MODES:
        engine, group = assemble(models[mode], case)
        engine.to(device)
        state, first = daylight(engine, group, n, index)
        if mode == "pool":
            day = first
        else:
            compare(day_states["pool"][1], state, group)
            if not torch.equal(first, day):
                raise ValueError("Unmatched first-day activity")
        day_states[mode] = engine, state
    for label in ("pool",) if calibration else arms(case):
        engine, state = day_states["direct" if label == "direct" else "pool"]
        fixed = weight if label == "calibrated" else FIXED.get(label)
        results[label] = night(engine, group, state, fixed)
    return {"seed": index, "day": day.tolist(), "arms": results}


def integers(raw, shape):
    x = torch.tensor(raw, dtype=torch.float64)
    if (
        x.shape != shape
        or not x.isfinite().all()
        or (x < 0).any()
        or not torch.equal(x, x.round())
    ):
        raise ValueError("Expected nonnegative event counts in every world")
    return x


def events(raw, n, case, steps):
    x = integers(raw, (n, len(COUNTS)))
    active = x[:, 0]
    if (x[:, 4:].sum(-1) > active).any() or (x[:, 3] > active).any():
        raise ValueError("More moves or life events than decisions")
    if case == "crowded":
        cap = a.d.DEFAULT.population.capacity
        if (active > cap * steps).any() or (
            (active == 0) & (x[:, 1:3].sum(-1) > 0)
        ).any():
            raise ValueError("Activity violates the physical capacity")
    elif (active != steps).any() or x[:, 4:].any():
        raise ValueError("An isolated body must live through the trial")
    return x


def check_moments(m, n, fixed):
    tol = 2e-6 * n
    if not m.isfinite().all() or (m < -tol).any() or (m > n + tol).any():
        raise ValueError("Decision statistics outside their ranges")
    w, s, tv, impact, go, other = m
    if (
        w.square() > n * s + tol
        or s > w + tol
        or impact > min(tv, w) + tol
        or impact < w + tv - n - tol
        or tv + tol < (go - other).abs()
    ):
        raise ValueError("Inconsistent decision statistics")
    if fixed is not None and (
        abs(w - fixed * n) > tol
        or abs(s - fixed**2 * n) > tol
        or abs(impact - fixed * tv) > tol
    ):
        raise ValueError("Fixed weight changed")


def rates(x, m):
    n, gain, harm, steps, births, deaths = x.tolist()
    if n <= 0:
        raise ValueError("No living decisions in an observation block")
    w, s, tv, impact, go, plain = (m / n).tolist()
    return {
        "alive": int(n),
        "births": int(births),
        "deaths": int(deaths),
        "net": 1000 * (gain - harm - a.SHARED.cost * steps) / n,
        "gain": 1000 * gain / n,
        "harm": 1000 * harm / n,
        "effort": 1000 * steps / n,
        "weight": w,
        "weight_sd": sqrt(max(0, s - w * w)),
        "disagreement": tv,
        "influence": impact,
        "proposed_full": go,
        "proposed_plain": plain,
    }


def inspect_night(v, size, capacity, case, fixed=None):
    n = len(size)
    blocks = a.d.LIGHT.night // BLOCK
    night = events(v["worlds"], n, case, a.d.LIGHT.night)
    remaining = integers(v["remaining"], (n,))
    by_block = integers(v["counts"], (blocks, len(COUNTS)))
    m = torch.tensor(v["moments"], dtype=torch.float64)
    if (
        m.shape != (blocks, len(MOMENTS))
        or not torch.equal(by_block.sum(0), night.sum(0))
        or not torch.equal(size + night[:, 4] - night[:, 5], remaining)
        or (remaining > capacity).any()
        or (night[:, 0] < size).any()
        or ((size == 0) & (night[:, 0] > 0)).any()
    ):
        raise ValueError("Inconsistent night counts")
    scores = []
    for x, h in zip(by_block, m, strict=True):
        if x[0] > capacity * n * BLOCK or x[3] > x[0] or x[4] + x[5] > x[0]:
            raise ValueError("Invalid activity over a block")
        check_moments(h, x[0], fixed)
        scores.append(rates(x, h))
    return {"all": rates(by_block.sum(0), m.sum(0)), "blocks": scores}


def inspect(row, case, seed, design=DEFAULT, *, weight=None):
    calibration = weight is None
    index, n = schedule(case, seed, design, calibrate=calibration)
    if row["seed"] != index or set(row["arms"]) != set(
        ("pool",) if calibration else arms(case)
    ):
        raise ValueError("Incomplete or mismatched conditions")
    day = events(row["day"], n, case, a.d.LIGHT.day)
    pop = a.d.DEFAULT.population
    founders, capacity = (pop.founders, pop.capacity) if case == "crowded" else (1, 1)
    size = founders + day[:, 4] - day[:, 5]
    if (size < 0).any() or (size > capacity).any() or (day[:, 0] < founders).any():
        raise ValueError("Inconsistent at dusk")
    data = {}
    for label, v in row["arms"].items():
        fixed = weight if label == "calibrated" else FIXED.get(label)
        data[label] = inspect_night(v, size, capacity, case, fixed)
    return data


def summarize_motor(rows):
    if set(rows) != set(WORLDS):
        raise ValueError("Every habitat is required")
    metrics = {}
    for case, values in rows.items():
        if set(values) != set(arms(case)):
            raise ValueError("Missing controls")
        for label, item in values.items():
            for metric, v in item["all"].items():
                metrics[f"{case}.{label}.{metric}"] = [
                    v,
                    *[x[metric] for x in item["blocks"]],
                ]
    for label in arms("sparse"):
        metrics[f"score.{label}"] = [
            0.5 * sum(metrics[f"{case}.{label}.net"][0] for case in MAIN)
        ]
    best = max(FIXED, key=lambda k: metrics[f"score.{k}"][0])
    metrics["score.best"] = metrics[f"score.{best}"]
    return {"metrics": metrics, "best": best}


def summarize(fits, *, repeats=32768):
    if set(fits) != set(a.SEEDS):
        raise ValueError("Expected eight starting motors")
    data = {
        k: torch.tensor(
            [fits[s]["metrics"][k] for s in a.SEEDS[1:]], dtype=torch.float64
        )
        for k in fits[a.SEEDS[0]]["metrics"]
    }
    contrasts = {
        f"score.{mode}-{other}": data["score." + mode] - data["score." + other]
        for mode in a.MODES
        for other in (*FIXED, "best", "calibrated", "direct")
        if mode != other
    }
    for mode in a.MODES:
        contrasts[f"weight.{mode}.sparse-crowded"] = (
            data[f"sparse.{mode}.weight"] - data[f"crowded.{mode}.weight"]
        )
    for case in WORLDS:
        for key in (
            "net",
            "gain",
            "harm",
            "effort",
            "influence",
            "weight",
            "weight_sd",
            "disagreement",
        ):
            for label in arms(case):
                name = f"{case}.{label}.{key}"
                contrasts[name] = data[name]
                if label in a.MODES or label == "full":
                    for other in ("plain", "full", "direct", "calibrated"):
                        if label != other and (label != "full" or other == "plain"):
                            contrasts[f"{case}.{label}-{other}.{key}"] = (
                                data[name] - data[f"{case}.{other}.{key}"]
                            )
    return {
        "seeds": list(a.SEEDS),
        "range": [
            "all",
            *[f"{i + 1}-{i + BLOCK}" for i in range(0, a.d.LIGHT.night, BLOCK)],
        ],
        "fits": {str(k): v for k, v in fits.items()},
        "means": {k: x.mean(0).tolist() for k, x in data.items()},
        "intervals": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def load_gates(gates, seed, root, fit, device):
    models = {
        mode: a.read(gates, seed, mode, root=root, device=device, fit=fit)
        for mode in a.MODES
    }
    hashes = {
        mode: hashlib.sha256(
            (gates / f"{mode}-{seed}.json.gz").read_bytes()
        ).hexdigest()
        for mode in a.MODES
    }
    return models, hashes


def settings(seed, case, weight, hashes, design):
    return {
        "seed": seed,
        "case": case,
        "weight": weight,
        "gates": hashes,
        "design": asdict(design),
        "counts": list(COUNTS),
        "moments": list(MOMENTS),
        "block": BLOCK,
    }


def evaluate(
    gates,
    seed,
    out,
    device="cpu",
    *,
    root=a.d.t.ROOT,
    design=DEFAULT,
    fit=a.DEFAULT,
    audit=False,
    reproduce=False,
    resume=False,
):
    models, hashes = load_gates(gates, seed, root, fit, "cpu" if audit else device)

    def run(case, weight=None):
        start = monotonic()
        label = ("calibrate-" if weight is None else "") + case
        path = out / f"{label}-{seed}.json.gz"
        meta = settings(seed, case, weight, hashes, design)
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            data = load(path)
            if data["settings"] != meta:
                raise ValueError("Changed calibration, condition or gate")
        if not reuse or reproduce:
            row = measure(models, case, seed, design, weight=weight)
            if reproduce and row != data["results"]:
                raise ValueError("Night evaluation differs on replay")
            data = {
                "settings": meta,
                "device": str(device),
                "torch": str(torch.__version__),
                "results": row,
            }
        result = inspect(data["results"], case, seed, design, weight=weight)
        if not reuse:
            save(path, data)
        print(
            seed,
            label,
            "weight",
            round(result["pool"]["all"]["weight"], 4),
            *(f"{k}={v['all']['net']:.3f}" for k, v in result.items()),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
        return result

    weights = {case: run(case)["pool"]["all"]["weight"] for case in MAIN}
    rows = {case: run(case, weights.get(case, weights["sparse"])) for case in WORLDS}
    return summarize_motor(rows)


def study(
    out,
    gates=GATES,
    device="cpu",
    *,
    seeds=a.SEEDS,
    root=a.d.t.ROOT,
    design=DEFAULT,
    fit=a.DEFAULT,
    audit=False,
    reproduce=False,
    resume=False,
):
    if (
        not seeds
        or set(seeds) - set(a.SEEDS)
        or len(set(seeds)) != len(seeds)
        or sum((audit, reproduce, resume)) > 1
    ):
        raise ValueError("Choose distinct available motors and only one run mode")
    fits = {}
    for seed in seeds:
        result = evaluate(
            gates,
            seed,
            out,
            device,
            root=root,
            design=design,
            fit=fit,
            audit=audit,
            reproduce=reproduce,
            resume=resume,
        )
        fits[seed] = result
        print(
            "paired",
            seed,
            "best",
            result["best"],
            *(
                round(result["metrics"]["score." + k][0], 5)
                for k in ("pool", "direct", "calibrated", "best")
            ),
            flush=True,
        )
    if tuple(seeds) == a.SEEDS and design == DEFAULT and fit == a.DEFAULT:
        summary = summarize(fits)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != summary:
                raise ValueError("Evaluation summary differs")
        else:
            save(path, summary)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=a.d.t.ROOT)
    p.add_argument("--gates", type=Path, default=GATES)
    p.add_argument("--out", type=Path, default=Path("runs/evaluation-arbitration"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=a.SEEDS)
    mode = p.add_mutually_exclusive_group()
    for name in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + name, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
