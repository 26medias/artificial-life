"""Contrast a genuinely depleted body with one that receives a sudden reading."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis import meals
from alife.analysis.estimates import paired_curves
from alife.core import Layout, RandomStream
from alife.experiments import evaluate_hunger as e
from alife.experiments.archive import load, save
from alife.learning.reserves import rollout, traced_batch

h = e.h
DEFAULT = e.Design(seed=188201, pairs=188101)
BOOT = 188301
OUT = Path("runs/need")
MODES, SEEDS = h.MODES, h.SEEDS
END = {"hungry": (2, 8), "frail": (8, 4), "both": (2, 4), "neither": (8, 8)}
SWITCH = {"intact": (True, True), "current": (False, True), "history": (True, False)}
MEASURES = ("intake", "pool0", "pool1")
PRIMARY = "harmful.familiar.intact-current"
AXES = (meals.NEEDS, meals.MENUS, meals.TRIED, meals.ACTIONS, meals.SCORES)


def histories(model, mode, layout, sign, sites):
    """Construct the four donor histories with real settlement at every step."""
    inputs = {}
    outcome = layout.zeros(1, 2)
    outcome[..., sign] = 1
    for label, (energy, health) in END.items():
        # After a sample and two waits the net changes are -1 and +3 or -2.
        stores = layout.zeros(2)
        stores[..., 0] = energy + 1
        stores[..., 1] = health - 3 + sign * h.MEAL.damage
        feedback = layout.zeros(2)
        memory = model.initial(layout, {})
        for t in range(3):
            choice = layout.full(int(t == 0), dtype=torch.long)
            measured = h.MEAL.stores.sense(stores)
            obs = {
                "sites": sites[t],
                "feedback": feedback,
                "internal": torch.full_like(measured, 0.5)
                if mode == "unfelt"
                else measured,
            }
            memory = model.step(obs, memory, forced=choice).memory
            stores, alive, feedback = h.MEAL.settle(
                stores, layout.founders(), outcome, choice
            )
            if not alive.all():
                raise ValueError("Forced history was lethal")
        if (
            feedback.any()
            or not memory["occupied"].sum(-1).eq(1).all()
            or not stores[..., 0].eq(energy).all()
            or not stores[..., 1].eq(health).all()
        ):
            raise ValueError("Unexpected contact history or terminal reserves")
        inputs[label] = (memory, h.MEAL.stores.sense(stores))
    for memory, _ in inputs.values():
        for key in ("keys", "effects", "occupied", "previous", "familiar"):
            if not torch.equal(memory[key], inputs["neither"][0][key]):
                raise ValueError("Reserve history altered material recognition")
    return inputs


@torch.inference_mode()
def probe(model, mode, design=DEFAULT):
    layout = Layout(design.probe, 1, torch.device("cpu"))
    rng = RandomStream(design.pairs, "cpu", "need")
    shape = (*layout.shape, 1, h.DEFAULT.channels)
    marks = rng.fork("marks").uniform(2, *shape) * 2 - 1
    noise = h.DEFAULT.noise * rng.fork("noise").normal(4, *shape)
    scores = {}
    for sign, label in enumerate(e.VIEWS):
        data = histories(model, mode, layout, sign, marks[0] + noise[:3])
        for j, view in enumerate(e.SIGNATURES):
            scene = {"sites": marks[j] + noise[3], "feedback": layout.zeros(2)}
            for name, (past, now) in SWITCH.items():
                block = []
                for k in END:
                    mem = data[k if past else "neither"][0]
                    levels = data[k if now else "neither"][1]
                    if mode == "unfelt":
                        levels = torch.full_like(levels, 0.5)
                    signals = model.step({**scene, "internal": levels}, mem).signals
                    row = torch.cat(
                        (signals["probability"][..., 1:], signals["levels"]), -1
                    )
                    block.append(
                        row.double().reshape(design.batches, -1, len(MEASURES)).mean(1)
                    )
                scores[f"{label}.{view}.{name}"] = torch.stack(block).tolist()
    return scores


def check_probe(scores, mode, design):
    names = {f"{a}.{b}.{c}" for a in e.VIEWS for b in e.SIGNATURES for c in SWITCH}
    if set(scores) != names or mode not in MODES:
        raise ValueError("Incomplete set of histories or unknown treatment")
    result = {}
    for sign in e.VIEWS:
        for view in e.SIGNATURES:
            prefix = f"{sign}.{view}."
            reference = torch.tensor(scores[prefix + "intact"], dtype=torch.double)[-1]
            for key in SWITCH:
                name = prefix + key
                x = torch.tensor(scores[name], dtype=torch.double)
                if (
                    x.shape != (len(END), design.batches, len(MEASURES))
                    or not x.isfinite().all()
                    or x.min() < 0
                    or x.max() > 1
                    or not torch.equal(x[-1], reference)
                    or (mode == "unfelt" and not torch.equal(x, reference.expand_as(x)))
                ):
                    raise ValueError(
                        "Invalid probe, unmatched reference or dependence on a hidden sense"
                    )
                for role, values in zip(END, x, strict=True):
                    result[name + "." + role] = values.mean(0)
                result[name + ".conflict"] = (x[0] - x[1]).mean(0)
            result[prefix + "intact-current"] = (
                result[prefix + "intact.conflict"] - result[prefix + "current.conflict"]
            )
    return result


def current(design, i):
    layout = Layout(design.worlds, 1, torch.device("cpu"))
    return traced_batch(h.DEFAULT, h.MEAL, layout, design.seed, i)


@torch.inference_mode()
def run(model, mode, design=DEFAULT):
    batches = []
    for i in range(design.batches):
        life, draws, lanes = current(design, i)
        record = rollout(model, h.MEAL, life, draws, internal=mode != "unfelt")
        actions = record["choice"]
        batches.append(
            {
                "actions": actions.squeeze(-1).tolist(),
                "counts": meals.ledger(life, lanes, actions, h.MEAL, recorded=record),
            }
        )
    return {"probes": probe(model, mode, design), "batches": batches}


def free_metrics(counts, design):
    """Pool opportunities within fit before comparing the fitted controllers."""

    def total(k):
        return sum(b[k] for b in counts)

    worlds = design.worlds * design.batches
    table = torch.tensor([b["table"] for b in counts], dtype=torch.long).sum(0)
    n, survived, lost, avoidable, last = table.unbind(-1)
    if (
        table.shape != tuple(map(len, AXES))
        or (table < 0).any()
        or int(survived.sum()) != total("lifetime")
        or int((survived + lost).sum()) != total("ceiling")
        or int((n - survived).sum()) + total("end") != worlds
        or (last > lost).any()
        or (avoidable > n - survived).any()
        or n[:, 0, :, 1].any()
        or lost[:, :, :, 1].any()
    ):
        raise ValueError("Impossible lifetime, missed loss or invalid meal")
    result = {
        "lifetime": total("lifetime") / worlds,
        "ceiling": total("ceiling") / worlds,
        "survivors": total("end") / worlds,
        "lost": float(lost.sum()) / worlds,
        "avoidable": float(avoidable.sum()) / worlds,
        "lost_on_death": float(last.sum()) / worlds,
    }
    for j, menu in enumerate(meals.MENUS):
        for k, action in enumerate(meals.ACTIONS):
            name = menu + "." + action
            result[name + ".count"] = float(n[:, j, :, k].sum()) / worlds
            result[name + ".lost"] = float(lost[:, j, :, k].sum()) / worlds
    for i, need in enumerate(meals.NEEDS):
        for label, idx in (
            ("each", slice(None)),
            ("tried", slice(1, 2)),
            ("untried", slice(0, 1)),
        ):
            name = need + "." + label
            calls = int(n[i, 0, idx].sum())
            meals_taken = int(n[i, 0, idx, 2].sum())
            lived = int(survived[i, 0, idx].sum())
            result[name + ".calls"] = calls
            result[name + ".eaten"] = meals_taken
            result[name + ".loss"] = float(lost[i, 0, idx].sum()) / worlds
            result[name + ".per_life"] = calls / worlds
            result[name + ".intake"] = meals_taken / calls if calls else None
            result[name + ".viable"] = lived / calls if calls else None
    return {
        k: None if v is None else torch.tensor([v], dtype=torch.double)
        for k, v in result.items()
    }


def inspect(data, mode, design=DEFAULT, *, rebuild=True):
    probes = check_probe(data["probes"], mode, design)
    batches = data["batches"]
    if len(batches) != design.batches:
        raise ValueError("Incomplete currents")
    if rebuild:
        for i, b in enumerate(batches):
            commands = torch.as_tensor(b["actions"])
            life, _, lanes = current(design, i)
            if b["counts"] != meals.ledger(life, lanes, commands[..., None], h.MEAL):
                raise ValueError("Recorded commands disagree with survival accounting")
    return {**probes, **free_metrics([x["counts"] for x in batches], design)}


def summarize(rows, *, repeats=32768):
    if set(rows) != {(seed, mode) for seed in SEEDS for mode in MODES}:
        raise ValueError("Need all training seeds and all treatments")
    cells = {}
    keys = set(rows[SEEDS[0], MODES[0]])
    ceiling = rows[SEEDS[0], MODES[0]]["ceiling"]
    for scores in rows.values():
        if set(scores) != keys or not torch.equal(scores["ceiling"], ceiling):
            raise ValueError("Unmatched scores or currents")
    for name in sorted(keys):
        for mode in MODES:
            cells[f"{mode}.{name}"] = [rows[seed, mode][name] for seed in SEEDS]
    for mode in ("latent", "unfelt", "grounded"):
        for name in ("lifetime", "lost_on_death", "avoidable", PRIMARY):
            cells[f"immediate-{mode}.{name}"] = [
                rows[s, "immediate"][name] - rows[s, mode][name] for s in SEEDS
            ]
    complete = {
        name: torch.stack(series[1:])
        for name, series in cells.items()
        if all(value is not None for value in series[1:])
    }
    estimates = {}
    names = list(complete)
    for i in range(0, len(names), 48):
        group = {k: complete[k] for k in names[i : i + 48]}
        summary = paired_curves(group, seed=BOOT, repeats=repeats)
        estimates.update(summary.pop("estimates"))
    return {
        "seeds": list(SEEDS),
        "development": SEEDS[0],
        "fits": {
            k: [v.tolist() if v is not None else None for v in values]
            for k, values in cells.items()
        },
        "missing": sorted(set(cells) - set(complete)),
        "estimates": estimates,
        **summary,
    }


def settings(root, seed, mode, design):
    return {
        "training": seed,
        "mode": mode,
        "design": asdict(design),
        "source": hashlib.sha256(
            (root / f"{mode}-{seed}.json.gz").read_bytes()
        ).hexdigest(),
        "current": asdict(h.DEFAULT),
        "meal": asdict(h.MEAL),
        "conditions": [[k, *v] for k, v in END.items()],
        "interventions": {k: list(v) for k, v in SWITCH.items()},
        "measures": list(MEASURES),
        "axes": [list(v) for v in AXES],
    }


def study(
    out=OUT,
    *,
    root=e.ROOT,
    seeds=SEEDS,
    modes=MODES,
    design=DEFAULT,
    audit=False,
    resume=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or not modes
        or set(seeds) - set(SEEDS)
        or set(modes) - set(MODES)
        or len(set(modes)) != len(modes)
        or len(set(seeds)) != len(seeds)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Specify unique fits and at most one archive operation")
    rows = {}
    baseline = None
    for seed in seeds:
        for mode in modes:
            t = monotonic()
            path = out / f"{mode}-{seed}.json.gz"
            cfg = settings(root, seed, mode, design)
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                saved = load(path)
                if saved["settings"] != cfg:
                    raise ValueError("Changed source or design")
                data = saved["measurements"]
            if not reuse or reproduce:
                model = h.read(root, mode, seed)
                fresh = run(model, mode, design)
                if reproduce and fresh != data:
                    raise ValueError("Changed choices, survival or paired responses")
                data = fresh
            scores = inspect(data, mode, design, rebuild=reuse and not reproduce)
            rows[seed, mode] = scores
            bound = [b["counts"]["ceiling"] for b in data["batches"]]
            if baseline is not None and bound != baseline:
                raise ValueError("Unmatched batch ceilings")
            baseline = bound
            if not reuse:
                save(path, {"settings": cfg, "measurements": data})
            print(
                seed,
                mode,
                *[
                    f"{name}={float(scores[name][0]):.6f}"
                    for name in (
                        "lifetime",
                        "ceiling",
                        "harmful.familiar.intact.conflict",
                        "harmful.familiar.current.conflict",
                        PRIMARY,
                    )
                ],
                "seconds",
                round(monotonic() - t, 1),
                flush=True,
            )
    if set(seeds) == set(SEEDS) and set(modes) == set(MODES):
        path = out / "summary.json"
        summary = summarize(rows, repeats=repeats)
        if audit or reproduce:
            if load(path) != summary:
                raise ValueError("Changed estimates or missing-case treatment")
        else:
            save(path, summary)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=e.ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
