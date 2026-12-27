"""Follow one organism, reproduce a history, then change a single feedback signal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from alife.core.checkpoint import load, save
from alife.core.trace import Life, write_life
from alife.experiments.adaptation import restore
from alife.habitats.sampling import Trial, assay


@torch.no_grad()
def experiment(policy: Path, out: Path, *, seed=7787, tick=6):
    trial = Trial(steps=32, probability=1.0, jitter=0)
    if not 1 <= tick < trial.steps:
        raise ValueError("Choose a tick following at least one experience")
    out.mkdir(parents=True, exist_ok=True)
    brain, report = restore(policy)
    engine = assay(brain, trial, debug=True)
    identity = Life("subjects", 0, 0)
    state = engine.start(seed=seed)
    path = out / "experience.pt"
    recipe = {"trial": vars(trial), "policy": report["method"], "seed": report["seed"]}
    with (out / "prior.jsonl").open("w") as stream:
        for _ in range(tick):
            step = engine(state)
            write_life(stream, identity, state, step)
            state = step.state
    save(path, engine, state, recipe=recipe)

    def branch(name, state):
        actions = []
        with (out / f"{name}.jsonl").open("w") as stream:
            while state.tick < trial.steps:
                step = engine(state)
                write_life(stream, identity, state, step)
                actions.append(step.records[identity.group].actions["site"].item())
                state = step.state
        return actions

    actual = branch("actual", state)
    again = branch("replay", load(path, engine, recipe=recipe))
    if (
        actual != again
        or (out / "actual.jsonl").read_bytes() != (out / "replay.jsonl").read_bytes()
    ):
        raise RuntimeError("Checkpoint replay did not match the original history")
    alternate = load(path, engine, recipe=recipe)
    body = alternate.groups[identity.group].body
    # Counterfactual perception. Physical balance and future offers are held
    # fixed at the branch. Only the report about the last outcome changes.
    body["feedback"] = body["feedback"].flip(-1)
    changed = branch("counterfactual", alternate)
    differences = [
        i + tick for i, (a, b) in enumerate(zip(actual, changed, strict=True)) if a != b
    ]
    return {
        "seed": seed,
        "branch_tick": tick,
        "reproduced": True,
        "different_action_ticks": differences,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--policy",
        type=Path,
        default=Path("results/adaptation/policies/hybrid-401.json.gz"),
    )
    p.add_argument("--out", type=Path, default=Path("runs/experience"))
    p.add_argument("--seed", type=int, default=7787)
    p.add_argument("--tick", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(experiment(args.policy, args.out, seed=args.seed, tick=args.tick)))
