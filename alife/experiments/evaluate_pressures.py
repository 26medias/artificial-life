"""Measure close travel, peer dependence and survival in separate trials."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.analysis.travel import Travel, describe_motion, movement_rows
from alife.experiments import pressures as p
from alife.experiments.archive import load, save
from alife.experiments.group_tests import controls

FITS = Path("runs/pressures")
BASE = Travel(seed=175201, corrections=8)
STRICT = replace(BASE, seed=175301, corrections=16)
BOOT = 175351
GROUP = "cohort"
MOTION = ("absent", "harmless")
RISKS = ("short", "long")
PRIMARY = ("both", "capture", "starve")


@dataclass(frozen=True)
class Condition:
    policy: str
    eye: str = "intact"
    contact: bool = True


CASES = {
    **{k: Condition(k) for k in PRIMARY},
    "occluded": Condition("occluded", "occluded"),
    "masked": Condition("both", "occluded"),
    "scrambled": Condition("both", "scrambled"),
    "blank": Condition("both", contact=False),
    "initial": Condition("unselected"),
    "neutral": Condition("neutral"),
    "straight": Condition("straight"),
}
STRICT_CASES = (*PRIMARY, "masked")


def controllers(seed, root=FITS, source=p.SOURCE, *, search=p.SEARCH):
    targets = {name: p.opponent(seed, source, reach=name) for name in RISKS}
    weights = {}
    hashes = {}
    for k in p.RISKS:
        path = root / f"{k}-{seed}.json"
        weights[k] = p.validate(load(path), seed, k, targets["short"], search)
        hashes[k] = hashlib.sha256(path.read_bytes()).hexdigest()
    refs = controls(search, len(weights["both"]), seed, "cpu")
    return {**weights, **refs}, targets, hashes


def config(base, seed):
    return replace(base, seed=base.seed + p.SEEDS.index(seed))


def assemble(case, context, weights, targets, cfg, device, search=p.SEARCH):
    if context not in (*MOTION, *RISKS):
        raise ValueError("Unknown evaluation context")
    arm = CASES[case]
    w = weights[arm.policy][None].to(device)
    arena = replace(
        p.ARENA,
        lethal=context in RISKS,
        threat=context != "absent",
        projection_steps=cfg.corrections,
        detection=p.h.REACH["long" if context == "long" else "short"],
    )
    kwargs = {
        "arena": arena,
        "eye": arm.eye,
        "contact": arm.contact,
        "hidden": search.hidden,
    }
    if context == "absent":
        return p.g.build(w, **kwargs)
    target = targets["long" if context == "long" else "short"]
    return p.build(w, target[None].to(device), **kwargs)


@torch.inference_mode()
def movement(sim, cfg):
    arena = sim.habitat.cfg
    if arena.lethal:
        raise ValueError("Measure collective travel with fixed membership")
    state = sim.start(cfg.worlds, seed=cfg.seed)
    positions = []
    velocities = []
    steps = []
    for t in range(cfg.steps):
        previous = state.groups[GROUP].body["position"]
        state = sim(state).state
        body = state.groups[GROUP].body
        if t >= cfg.start - cfg.window + 1:
            velocities.append(body["velocity"])
        if t >= cfg.start:
            positions.append(body["position"])
            steps.append(arena.box.displacement(body["position"] - previous))
    if not state.groups[GROUP].alive.all():
        raise ValueError("The fixed census changed")
    result = describe_motion(velocities, positions, arena, cfg)
    # Projection after a collision can change an individual's displacement.
    # The equal and opposite corrections should preserve mean translation.
    actual = torch.stack(steps).double().mean((0, 2)).norm(dim=-1) / arena.speed
    result["displacement"] = actual.tolist()
    return result


@torch.inference_mode()
def survival(sim, cfg):
    habitat = sim.habitat
    if (
        not habitat.cfg.lethal
        or not habitat.risks.capture
        or not habitat.risks.starvation
    ):
        raise ValueError("Both causes of death are required for survival tests")
    state = sim.start(cfg.worlds, seed=cfg.seed)
    cohort = state.groups[GROUP]
    alive = torch.zeros_like(cohort.uid)
    causes = torch.zeros_like(alive)
    logs = []
    invalid = torch.zeros((), dtype=torch.bool, device=state.device)
    for _ in range(cfg.steps):
        stock = state.fields["surface"][..., 0]
        refill = ((1.0 - stock) * habitat.cover.refill).double().sum((-1, -2))
        step = sim(state)
        state = step.state
        record = step.records[GROUP]
        capture, empty = (record.events[k] for k in ("captured", "starved"))
        invalid |= (record.died != (capture ^ empty)).any() | (capture & empty).any()
        invalid |= (capture.sum(1) != state.fields["attempt"].long()).any()
        alive += state.groups[GROUP].alive
        causes += capture.long() + 2 * empty.long()
        logs.append(
            torch.stack(
                (
                    record.events["received"].double().sum(1),
                    record.events["loss"].double().sum(1),
                    refill,
                ),
                1,
            )
        )
    if invalid:
        raise ValueError("Death or hunter events disagree")
    final = state.groups[GROUP].body["energy"].double().sum(1)
    stock = state.fields["surface"][..., 0].double().sum((-1, -2))
    received, loss, refill = torch.stack(logs).sum(0).unbind(-1)
    return {
        "alive": alive.tolist(),
        "cause": causes.tolist(),
        "received": received.tolist(),
        "loss": loss.tolist(),
        "energy": final.tolist(),
        "stock": stock.tolist(),
        "refill": refill.tolist(),
    }


def inspect_movement(row, cfg):
    metrics = movement_rows(cfg, p.ARENA, row)
    x = torch.tensor(row["displacement"], dtype=torch.float64)
    if (
        x.shape != (cfg.worlds,)
        or not x.isfinite().all()
        or not torch.allclose(x, metrics["translation"], rtol=0, atol=2e-5)
    ):
        raise ValueError("Realized group displacement disagrees with propulsion")
    metrics["any_joint"] = metrics["joint"].gt(0).double()
    return metrics, float((x - metrics["translation"]).abs().max())


def inspect_survival(row, cfg):
    arena = p.ARENA
    n = arena.count
    alive = torch.tensor(row["alive"])
    code = torch.tensor(row["cause"])
    if (
        any(x.dtype != torch.long or x.shape != (cfg.worlds, n) for x in (alive, code))
        or alive.min() < 0
        or alive.max() > cfg.steps
        or code.min() < 0
        or code.max() > 2
        or not torch.equal(code == 0, alive == cfg.steps)
    ):
        raise ValueError("Invalid lifetime or cause of death")
    captured, starved = code == 1, code == 2
    times = alive.masked_fill(~captured, cfg.steps + arena.cooldown + 1).sort(-1).values
    if (
        ((times[:, 1:] - times[:, :-1]) <= arena.cooldown) & (times[:, 1:] < cfg.steps)
    ).any():
        raise ValueError("The hunter caught two bodies before recovering")
    arrays = [
        torch.tensor(row[k], dtype=torch.float64)
        for k in ("received", "loss", "energy", "stock", "refill")
    ]
    if any(
        v.shape != (cfg.worlds,) or (v < 0).any() or not v.isfinite().all()
        for v in arrays
    ):
        raise ValueError("Invalid reserves or intake")
    received, loss, energy, stock, refill = arrays
    ground = p.g.GROUND
    cells = ground.cells**2
    errors = (
        torch.stack(
            (
                n * ground.reserve + received - loss - energy,
                cells + refill - received - stock,
            )
        )
        .abs()
        .amax(1)
    )
    if (
        errors.max() > 5e-4
        or (energy > (code == 0).sum(1) * ground.capacity + 1e-4).any()
        or (stock > cells + 1e-4).any()
        or (received > p.g.LAYER.rate * (alive + (code != 0)).sum(-1) + 1e-4).any()
    ):
        raise ValueError("Unbalanced surface or body energy")
    return {
        "ticks": alive.double().mean(1),
        "survivors": (code == 0).double().mean(1),
        "captured": captured.double().mean(1),
        "starved": starved.double().mean(1),
        "received": received / n,
        "loss": loss / n,
        "energy": energy / n,
    }, errors.tolist()


def inspect(results, cfg):
    if set(results) != {*MOTION, *RISKS}:
        raise ValueError("Incomplete contexts")
    values = {}
    checks = {}
    for context in MOTION:
        metrics, error = inspect_movement(results[context], cfg)
        checks[context + ".translation"] = error
        values.update({context + "." + k: float(v.mean()) for k, v in metrics.items()})
    for context in RISKS:
        metrics, errors = inspect_survival(results[context], cfg)
        values.update({context + "." + k: float(v.mean()) for k, v in metrics.items()})
        checks[context + ".body"] = errors[0]
        checks[context + ".surface"] = errors[1]
    return {"metrics": values, "errors": checks}


def summarize(records, cases, *, repeats=32768):
    if set(records) != set(p.SEEDS) or any(
        set(v) != set(cases) for v in records.values()
    ):
        raise ValueError("Use every search and every condition")
    keys = records[p.SEEDS[0]]["both"]["metrics"]
    values = {}
    for case in cases:
        for k in keys:
            values[case + "." + k] = torch.tensor(
                [[records[s][case]["metrics"][k]] for s in p.SEEDS[1:]],
                dtype=torch.float64,
            )
    contrasts = {}
    for k in keys:
        both = values["both." + k]
        contrasts["both." + k] = both
        for case in cases:
            if case != "both":
                contrasts["both-" + case + "." + k] = both - values[case + "." + k]
        if k.endswith((".joint", ".joint_connected", ".ticks")):
            contrasts["both-max." + k] = both - torch.maximum(
                values["capture." + k], values["starve." + k]
            )
    return {
        "seeds": list(p.SEEDS),
        "cases": list(cases),
        "fits": {str(k): v for k, v in records.items()},
        "means": {k: float(x.mean()) for k, x in values.items()},
        "intervals": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def evaluate(case, weights, targets, cfg, device, search=p.SEARCH):
    data = {}
    for context in (*MOTION, *RISKS):
        sim = assemble(case, context, weights, targets, cfg, device, search)
        data[context] = (movement if context in MOTION else survival)(sim, cfg)
    return data


def trial(
    cfg,
    case,
    seed,
    models,
    out,
    device,
    search=p.SEARCH,
    *,
    resume=False,
    reproduce=False,
    audit=False,
):
    weights, targets, hashes = models
    path = out / f"{case}-{seed}.json.gz"
    spec = CASES[case]
    settings = {
        "cfg": asdict(cfg),
        "condition": asdict(spec),
        "search": asdict(search),
        "seed": seed,
        "training": hashes,
        "targets": {k: v.tolist() for k, v in targets.items()},
        "controller": weights[spec.policy].tolist(),
        "arena": asdict(p.ARENA),
        "detection": p.h.REACH,
        "ground": asdict(p.g.GROUND),
        "surface": asdict(p.g.LAYER),
    }
    start = monotonic()
    reuse = reproduce or audit or (resume and path.exists())
    if reuse:
        data = load(path)
        if data["settings"] != settings:
            raise ValueError("Changed population, policies or trial")
    if not reuse or reproduce:
        raw = evaluate(case, weights, targets, cfg, device, search)
        if reproduce and data["results"] != raw:
            raise ValueError("Movement or survival differs")
        data = {
            "settings": settings,
            "results": raw,
            "torch": str(torch.__version__),
            "device": str(device),
        }
    result = inspect(data["results"], cfg)
    if not reuse:
        save(path, data)
    print(
        seed,
        cfg.corrections,
        case,
        *(
            round(result["metrics"][k], 6)
            for k in (
                "absent.aligned",
                "absent.close",
                "absent.joint",
                "harmless.joint",
                "short.ticks",
                "long.ticks",
            )
        ),
        "seconds",
        round(monotonic() - start, 1),
        flush=True,
    )
    return result


def study(
    out,
    root=FITS,
    device="cpu",
    *,
    source=p.SOURCE,
    seeds=p.SEEDS,
    search=p.SEARCH,
    base=BASE,
    strict=STRICT,
    audit=False,
    resume=False,
    reproduce=False,
):
    if (
        not seeds
        or set(seeds) - set(p.SEEDS)
        or len(set(seeds)) != len(seeds)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Choose distinct search seeds and one run mode")
    records = {"main": {}, "strict": {}}
    for seed in seeds:
        models = controllers(seed, root, source, search=search)
        for mode, design, cases in (
            ("main", base, tuple(CASES)),
            ("strict", strict, STRICT_CASES),
        ):
            cfg = config(design, seed)
            records[mode][seed] = {
                k: trial(
                    cfg,
                    k,
                    seed,
                    models,
                    out / mode,
                    device,
                    search,
                    audit=audit,
                    resume=resume,
                    reproduce=reproduce,
                )
                for k in cases
            }
    if (
        tuple(seeds) == p.SEEDS
        and search == p.SEARCH
        and base == BASE
        and strict == STRICT
    ):
        for mode, cases in (("main", tuple(CASES)), ("strict", STRICT_CASES)):
            path = out / mode / "summary.json"
            report = summarize(records[mode], cases)
            if audit or reproduce:
                if load(path) != report:
                    raise ValueError("Summary differs")
            else:
                save(path, report)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/evaluation-pressures"))
    parser.add_argument("--root", type=Path, default=FITS)
    parser.add_argument("--source", type=Path, default=p.SOURCE)
    parser.add_argument("--seeds", nargs="+", type=int, default=p.SEEDS)
    parser.add_argument("--device", default="cpu")
    action = parser.add_mutually_exclusive_group()
    for name in ("audit", "resume", "reproduce"):
        action.add_argument("--" + name, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
