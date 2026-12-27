"""Evaluate private regulation of retrieval against fixed and replay controls."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.experiments.adaptation import SEEDS, restore
from alife.experiments.evaluate_adaptation import describe, test_data
from alife.experiments.modulation import KINDS, POLICIES, TRIAL, read
from alife.experiments.retention import STORES, exposure, transplant
from alife.habitats.sampling import benefit, sample
from alife.learning.sampling import rollout

CALIBRATION = 280189
EVALUATION = 312397
LEVELS = (0.50, 0.80, 0.90, 0.94, 0.97, 0.98, 0.99, 0.995, 1.0)


def cases():
    fixed = replace(TRIAL, steps=96, change="fixed", jitter=0)
    changing = replace(fixed, change="reverse", probability=1.0)
    return {
        "training": TRIAL,
        "stable": fixed,
        "reverse": changing,
        "sparse": replace(changing, change="pair"),
        "redraw": replace(changing, change="redraw"),
        "six": replace(changing, materials=6),
        "many": replace(changing, materials=32),
        "noisy": replace(fixed, noise=0.40),
        "scrambled": replace(changing, scrambled=True),
    }


@torch.no_grad()
def simulate(brain, schedule, draws, multipliers=None):
    """Use actual personal concentrations, a constant setting or a recorded trace."""
    memory = brain.initial(schedule.layout, {})
    feedback = schedule.layout.zeros(2)
    earned, values, actions, pool = [], [], [], []
    if isinstance(multipliers, (int, float)):
        multipliers = torch.full_like(draws, float(multipliers))
    if multipliers is not None and multipliers.shape != draws.shape:
        raise ValueError("An intervention must span the entire trial")
    for t, sites in enumerate(schedule.sites):
        decision = brain.step(
            {"sites": sites, "feedback": feedback},
            memory,
            {},
            draw=draws[t],
            multiplier=None if multipliers is None else multipliers[t],
        )
        memory = decision.memory
        choices = decision.actions["site"]
        feedback = sample(schedule.effects[t], choices)
        actions.append(choices)
        values.append(decision.signals["retention"])
        pool.append(decision.signals["modulation"])
        earned.append(benefit(feedback))
    return {
        "net": torch.stack(earned),
        "retention": torch.stack(values),
        "pool": torch.stack(pool),
        "actions": torch.stack(actions),
    }


@torch.no_grad()
def violations(model, worlds, device, *, seed=EVALUATION, clamp=False):
    """Branch the feedback from the eighth contact without changing its history."""
    data = exposure(worlds, 6, 0.09, None, device, seed=seed + 53)
    layout = data.layout
    state = model.initial(layout, {})
    feedback = layout.zeros(2)
    forced = layout.zeros(dtype=torch.long)
    for i in range(8):
        step = model.step(
            {"sites": data.frames[i], "feedback": feedback}, state, {}, forced=forced
        )
        state = step.memory
        feedback = data.outcomes[i]

    def branch(observed, history=state):
        r = model.step(
            {"sites": data.test, "feedback": observed}, history, {}, forced=forced
        )
        return r.signals["retention"]

    normal = branch(feedback)
    conflict = branch(feedback.flip(-1))
    out = {}
    for i, previous in enumerate(("benefit", "injury")):
        out[previous] = {
            "predicted_benefit": state["forecast"][:, i, 0].mean().item(),
            "repeat": normal[:, i].mean().item(),
            "reverse": conflict[:, i].mean().item(),
            "difference": (conflict[:, i] - normal[:, i]).mean().item(),
        }
    if clamp:
        for label, index in (("benefit", 0), ("injury", 1)):
            actual = torch.zeros_like(feedback)
            actual[..., index] = 1
            values = []
            for i in range(11):
                forecast = torch.empty_like(actual)
                forecast[..., 0] = i / 10
                forecast[..., 1] = 1 - i / 10
                values.append(branch(actual, {**state, "forecast": forecast}).mean(0))
            array = torch.stack(values).tolist()
            for slot, previous in enumerate(("benefit", "injury")):
                out[previous]["clamp_" + label] = [v[slot] for v in array]
    return out


def summarize(rows):
    summary = {}
    for name in rows[0]["cases"]:
        values = [r["cases"][name]["scores"] for r in rows]
        summary[name] = {k: describe([v[k] for v in values]) for k in values[0]}
    return summary


def measures(net, kinds=KINDS):
    scores = {k: v.mean().item() for k, v in net.items()}
    for k in kinds:
        for c in ["best", "full", "merge16", "recent5", k + "_yoked"]:
            scores[f"{k}-{c}"] = (net[k] - net[c]).mean().item()
    scores["leaky-direct"] = (net["leaky"] - net["direct"]).mean().item()
    if "fitted" in net:
        for name in KINDS:
            scores[f"fitted-{name}"] = (net["fitted"] - net[name]).mean().item()
    return scores


@torch.no_grad()
def evaluate(models, base, schedule, draws, best):
    ref = models["direct"]
    scores = {
        "full": simulate(ref, schedule, draws, 1.0)["net"],
        "best": simulate(ref, schedule, draws, best)["net"],
    }
    for name in ["recent5", "merge16"]:
        scores[name] = rollout(transplant(base, STORES[name]), schedule, draws).rewards
    dynamics = {}
    for name, model in models.items():
        actual = simulate(model, schedule, draws)
        rates = actual["retention"]
        replay = simulate(model, schedule, draws, rates)
        if not torch.equal(replay["actions"], actual["actions"]):
            raise RuntimeError("A self replay altered decisions")
        scores[name] = actual["net"]
        scores[name + "_yoked"] = simulate(model, schedule, draws, rates.roll(1, 1))[
            "net"
        ]
        dynamics[name] = {
            "multiplier": rates.mean((1, 2)).tolist(),
            "pool": actual["pool"].mean((1, 2)).tolist(),
        }
    return {
        "scores": measures(scores, models),
        "net": {k: t.mean((1, 2)).tolist() for k, t in scores.items()},
        "regulation": dynamics,
    }


@torch.no_grad()
def study(
    source, root, device, *, worlds=2048, seeds=SEEDS, tests=None, extended=False
):
    if worlds < 2:
        raise ValueError("Yoked comparisons require at least two worlds")
    cv, evaluation = (405081, 409177) if extended else (CALIBRATION, EVALUATION)
    kinds = (*KINDS, "fitted") if extended else KINDS
    calibration = test_data(TRIAL, worlds, device, cv)
    trials = cases() if tests is None else dict(tests)
    if extended and "reverse" in trials:
        trials["asynchronous"] = replace(trials["reverse"], jitter=32)
    schedules = {k: test_data(v, worlds, device, evaluation) for k, v in trials.items()}
    rows = []
    for seed in seeds:
        base, _ = restore(source / f"hybrid-{seed}.json.gz", device)
        models = {
            name: read(root / f"{name}-{seed}.json.gz", source, device)[0]
            for name in kinds
        }
        results = [
            simulate(models["direct"], *calibration, q)["net"].mean().item()
            for q in LEVELS
        ]
        best = LEVELS[results.index(max(results))]
        record = {
            "seed": seed,
            "calibration": results,
            "best": best,
            "violations": {
                k: violations(m, worlds, device, seed=evaluation, clamp=extended)
                for k, m in models.items()
            },
            "cases": {},
        }
        if extended:
            kin = models["fitted"].modulator.regulator.kinetics
            record["fitted_rates"] = {
                "uptake": kin.uptake.tolist(),
                "retention": kin.retention.tolist(),
            }
        for name, (data, draws) in schedules.items():
            result = evaluate(models, base, data, draws, best)
            record["cases"][name] = result
            print(
                seed,
                name,
                best,
                *[round(result["scores"][k], 4) for k in ("full", "best", *kinds)],
                flush=True,
            )
        rows.append(record)
    return {
        "worlds": worlds,
        "calibration_seed": cv,
        "test_seed": evaluation,
        "device": str(device),
        "torch": str(torch.__version__),
        "constants": list(LEVELS),
        "tests": {k: asdict(t) for k, t in trials.items()},
        "records": rows,
        "summary": summarize(rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=POLICIES)
    p.add_argument("--root", type=Path, default=Path("runs/modulation"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--cases", nargs="+", choices=tuple(cases()), default=tuple(cases()))
    p.add_argument("--extended", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/modulation.json"))
    args = p.parse_args()
    torch.set_num_threads(2)
    output = study(
        args.source,
        args.root,
        args.device,
        worlds=args.worlds,
        seeds=args.seeds,
        tests={k: cases()[k] for k in args.cases},
        extended=args.extended,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n"
    )
