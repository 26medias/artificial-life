"""Matched behavioral controls and counterfactual probes for private learning."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

import torch

from alife.core import Layout, RandomStream
from alife.experiments.adaptation import ALL_METHODS, METHODS, SEEDS, restore
from alife.habitats.sampling import Schedule, Trial, benefit, offered
from alife.learning.sampling import rollout
from alife.neural.sites import INTERVENTIONS

EVAL_SEED = 75229
GAPS = (0, 4, 16, 64)


def cases():
    base = Trial()
    reversal = replace(base, steps=48, jitter=0, probability=1.0)
    return {
        "standard": base,
        "reversal": reversal,
        "redraw": replace(reversal, change="redraw"),
        "stationary": replace(base, steps=96, change="fixed"),
        "twelve_materials": replace(base, materials=12),
        "six_sites": replace(base, sites=6),
        "noisy": replace(base, noise=0.40),
        "scrambled": replace(base, scrambled=True),
    }


def test_data(trial, worlds, device, seed):
    # Generate the entire test set and the shared quantiles on CPU once.
    layout = Layout(worlds, 1, torch.device("cpu"))
    rng = RandomStream(seed, "cpu", "test")
    data = offered(trial, layout, rng)
    draws = rng.fork("choices").uniform(trial.steps, *layout.shape)
    return Schedule(**{k: v.to(device) for k, v in vars(data).items()}), draws.to(
        device
    )


@torch.no_grad()
def performance(brain, schedule, draws, intervention="intact", *, trace=False):
    response = rollout(brain, schedule, draws, intervention=intervention)
    r = response.rewards.squeeze(-1)
    world = r.mean(0)
    info = {
        "net": world.mean().item(),
        "se": (world.std() / len(world) ** 0.5).item(),
        "oracle": benefit(schedule.effects).amax(-1).mean().item(),
        "first": r[0].mean().item(),
        "last": r[-4:].mean().item(),
        "forecast": (response.signals["forecast"] - response.effects)
        .square()
        .mean()
        .item(),
    }
    if trace:
        info["curve"] = r.mean(-1).tolist()
    return info


@torch.no_grad()
def retention(brain, worlds, seed, device, *, gaps=GAPS, intervention="intact"):
    """Within-history intervention on a single experience.

    Concatenating paired histories uses the slot axis. No step in the policy
    aggregates along that axis. The force instruction only affects the motor.
    """
    layout = Layout(worlds, 2, device)
    rng = RandomStream(seed, "cpu", "counterfactual")
    gap = max(gaps)
    f = brain.spec.features
    common = (2 * rng.uniform(gap + 3, worlds, 1, 3, f) - 1).to(device)
    stimuli = common.expand(-1, -1, 2, -1, -1)
    control = rng.uniform(gap + 1, worlds, 1) > 0.5
    feedback = (
        torch.stack([control, ~control], -1).float().to(device).expand(-1, -1, 2, -1)
    )
    # Tick 0 fills a distinct previous choice. At tick 1 both slots are
    # forced to touch site zero with identical histories. Tick 2 is a
    # secretion update site with only the last outcome differing.
    forced = layout.zeros(dtype=torch.long)
    state = brain.initial(layout, {})

    def respond(state, frame, effect):
        return brain.step(
            {"sites": frame, "feedback": effect},
            state,
            {},
            forced=forced,
            intervention=intervention,
        )

    state = respond(state, stimuli[0], layout.zeros(2)).memory
    cue = stimuli[1]
    state = respond(state, cue, feedback[0]).memory
    branch = torch.eye(2, device=device).expand(worlds, 2, 2)
    test = stimuli[-1].clone()
    test[:, :, 0] = cue[:, :, 0]
    out = {}
    for k in range(gap + 1):
        if k in gaps:
            pair = respond(state, test, branch)
            p = pair.signals["logits"].softmax(-1)[..., 0]
            delta = p[:, 0] - p[:, 1]
            info = {
                "benefit": p[:, 0].mean().item(),
                "injury": p[:, 1].mean().item(),
                "difference": delta.mean().item(),
                "paired_se": (delta.std() / len(delta) ** 0.5).item(),
            }
            if k == 0 and brain.spec.modular:
                for key in ("levels", "secretion"):
                    info[key] = pair.signals[key].mean(0).tolist()
            out[str(k)] = info
        if k < gap:
            state = respond(state, stimuli[k + 2], branch).memory
            branch = feedback[k + 1]
    return out


def describe(numbers):
    return {
        "mean": mean(numbers),
        "min": min(numbers),
        "max": max(numbers),
        "sd": stdev(numbers) if len(numbers) > 1 else None,
    }


def aggregate(records):
    summary = {}
    for method in dict.fromkeys(r["method"] for r in records):
        runs = [r for r in records if r["method"] == method]
        collect = {}
        for section in ["cases", "controls", "probe"]:
            metric = "difference" if section == "probe" else "net"
            collect[section] = {
                k: describe([r[section][k][metric] for r in runs])
                for k in runs[0][section]
            }
        collect["effects"] = {
            k: describe(
                [r["cases"]["standard"]["net"] - r["controls"][k]["net"] for r in runs]
            )
            for k in runs[0]["controls"]
        }
        summary[method] = collect
    comparisons = {}
    for a, b in [
        ("hybrid", "recurrent"),
        ("latent", "recurrent"),
        ("hybrid", "latent"),
    ]:
        if a not in summary or b not in summary:
            continue
        subset = {r["seed"]: r for r in records if r["method"] == b}
        comparisons[f"{a}-{b}"] = {
            k: describe(
                [
                    r["cases"][k]["net"] - subset[r["seed"]]["cases"][k]["net"]
                    for r in records
                    if r["method"] == a
                ]
            )
            for k in cases()
        }
    return {"methods": summary, "differences": comparisons}


def evaluate(
    root, worlds, device, *, methods=METHODS, seeds=SEEDS, test_seed=EVAL_SEED
):
    if worlds < 2:
        raise ValueError("At least two worlds are required for paired statistics")
    tasks = cases()
    samples = {k: test_data(t, worlds, device, test_seed) for k, t in tasks.items()}
    records = []
    for seed in seeds:
        for method in methods:
            brain, spec = restore(root / f"{method}-{seed}.json.gz", device)
            if spec["seed"] != seed or spec["method"] != method:
                raise ValueError("The fitted policy does not match the requested run")
            metrics = {
                k: performance(
                    brain,
                    x,
                    u,
                    trace=k in {"standard", "reversal", "redraw", "stationary"},
                )
                for k, (x, u) in samples.items()
            }
            controls = (INTERVENTIONS - {"intact"}) | {"shuffled"}
            if not brain.spec.modular:
                controls -= {"no_recall", "no_plasticity", "no_regulation"}
            neg = {
                k: performance(brain, *samples["standard"], intervention=k)
                for k in sorted(controls)
            }
            neg["greedy"] = performance(brain, samples["standard"][0], None)
            probe = retention(brain, worlds, test_seed, device)
            record = {
                "seed": seed,
                "method": method,
                "budget": spec["budget"],
                "cases": metrics,
                "controls": neg,
                "probe": probe,
                "training_curve": spec["curve"],
            }
            records.append(record)
            print(
                method,
                seed,
                "net",
                round(metrics["standard"]["net"], 4),
                "reset",
                round(neg["reset"]["net"], 4),
                "probe",
                round(probe["0"]["difference"], 4),
                flush=True,
            )
    return {
        "worlds": worlds,
        "test_seed": test_seed,
        "device": str(device),
        "torch": str(torch.__version__),
        "cases": {k: asdict(v) for k, v in tasks.items()},
        "summary": aggregate(records),
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worlds", type=int, default=2048)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=ALL_METHODS)
    parser.add_argument("--seeds", nargs="+", default=SEEDS, type=int)
    parser.add_argument("--root", type=Path, default=Path("runs/adaptation"))
    parser.add_argument("--out", type=Path, default=Path("runs/learning.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = evaluate(
        args.root, args.worlds, args.device, methods=args.methods, seeds=args.seeds
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
