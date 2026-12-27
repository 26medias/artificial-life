"""Intervene on individual concentrations of a fitted memory regulator."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from alife.experiments.adaptation import SEEDS
from alife.experiments.evaluate_adaptation import describe, test_data
from alife.experiments.evaluate_modulation import cases, simulate
from alife.experiments.modulation import POLICIES, read

TEST_SEED = 450743


@torch.no_grad()
def intervene(model, trial, trace, channels):
    """Override only chosen pool outputs, including their recurrent feedback.

    No donor states are recomputed after the recipient begins the intervention.
    The source array contains an independent open-loop recording per recipient.
    """
    if not channels or any(i not in (0, 1) for i in channels):
        raise ValueError("Select one or both levels")
    schedule, draws = trial
    if trace.shape != (*draws.shape, 2):
        raise ValueError("One donor trajectory per recipient is required")
    mask = torch.tensor([k in channels for k in (0, 1)], device=trace.device)
    tick = 0

    def clamp(module, inputs, outputs):
        nonlocal tick
        pool = torch.where(mask, trace[tick], outputs["pool"])
        tick += 1
        return {**outputs, "pool": pool}

    handle = model.modulator.regulator.register_forward_hook(clamp)
    try:
        result = simulate(model, schedule, draws)
    finally:
        handle.remove()
    if tick != len(draws):
        raise RuntimeError("Controller did not advance once per tick")
    return result


@torch.no_grad()
def paired(model, trial):
    original = simulate(model, *trial)
    trace = original["pool"]
    same = intervene(model, trial, trace, (0, 1))
    if not torch.equal(same["actions"], original["actions"]):
        raise RuntimeError("Self replay changed actions")
    donor = trace.roll(1, 1)
    recorded = simulate(model, *trial, original["retention"].roll(1, 1))
    scores = {"intact": original["net"].mean().item()}
    for label, slots in (("first", (0,)), ("second", (1,)), ("both", (0, 1))):
        other = intervene(model, trial, donor, slots)
        if label == "both" and not torch.equal(other["actions"], recorded["actions"]):
            raise RuntimeError("Two-level replay differs from multiplier replay")
        scores[label] = other["net"].mean().item()
        scores["loss_" + label] = (original["net"] - other["net"]).mean().item()
    scores["interaction"] = (
        scores["loss_both"] - scores["loss_first"] - scores["loss_second"]
    )
    return {
        "scores": scores,
        "means": trace.mean((0, 1, 2)).tolist(),
        "world_sd": trace.std(1).mean((0, 1)).tolist(),
    }


def study(
    source, root, device, worlds, *, seeds=SEEDS, kinds=("fitted", "leaky", "direct")
):
    if worlds < 2:
        raise ValueError("Use more than one world")
    configs = cases()
    configs["asynchronous"] = replace(configs["reverse"], jitter=32)
    tests = {
        name: test_data(configs[name], worlds, device, TEST_SEED)
        for name in ("training", "stable", "asynchronous", "sparse")
    }
    rows = []
    for seed in seeds:
        for kind in kinds:
            model, _ = read(root / f"{kind}-{seed}.json.gz", source, device)
            data = {name: paired(model, trial) for name, trial in tests.items()}
            rows.append({"seed": seed, "kind": kind, "cases": data})
            print(
                seed,
                kind,
                *[
                    round(data["training"]["scores"][k], 4)
                    for k in ("intact", "loss_first", "loss_second", "loss_both")
                ],
                flush=True,
            )
    summary = {}
    for kind in kinds:
        runs = [r["cases"] for r in rows if r["kind"] == kind]
        summary[kind] = {
            name: {
                key: describe([r[name]["scores"][key] for r in runs])
                for key in runs[0][name]["scores"]
            }
            for name in tests
        }
    return {
        "seed": TEST_SEED,
        "worlds": worlds,
        "device": device,
        "torch": str(torch.__version__),
        "records": rows,
        "summary": summary,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/modulation-long"))
    p.add_argument("--source", type=Path, default=POLICIES)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--out", type=Path, default=Path("runs/level-control.json"))
    args = p.parse_args()
    torch.set_num_threads(2)
    result = study(args.source, args.root, args.device, args.worlds, seeds=args.seeds)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
