"""Paired counterfactuals on matched initial conditions and held-out lives."""

import argparse
import json
from pathlib import Path

import torch

from .export import SETTINGS, read_bundle
from .model import Brain
from .world import STEPS, Arena


def load_brain(state):
    brain = Brain()
    missing, extra = brain.load_state_dict(
        {k: torch.tensor(v) for k, v in state.items()}, strict=False
    )
    if extra or any(not k.startswith(("critic.", "log_std")) for k in missing):
        raise ValueError(f"Unexpected network weights: {missing}, {extra}")
    return brain.eval()


@torch.no_grad()
def evaluate(brain, n=4096, seed=991):
    torch.manual_seed(seed)
    w = Arena(n, "cpu")
    w.start(w.danger)
    for _ in range(STEPS):
        w.step(brain.actor(w.observe(brain)))
    key, written = w.body.key, w.body.written
    data = {"first_contact_pct": 100 * written.mean().item()}
    for mode in ("full", "amnesia", "no_hormones", "hormones_only", "reversed"):
        metrics = {}
        for scenario in ("danger", "safe", "fast"):
            dangerous = scenario != "safe"
            torch.manual_seed(seed + 1)
            w.body.key, w.body.written = key, written
            w.start(w.danger if dangerous else -w.danger)
            if scenario == "fast":
                w.speed = w.speed * 1.5
            for _ in range(STEPS):
                w.step(brain.actor(w.observe(brain, mode)))
            if scenario == "fast":
                metrics["fast_bite_pct"] = 100 * w.hit.float().mean().item()
            elif dangerous:
                metrics["bite_pct"] = 100 * w.hit.float().mean().item()
                metrics["danger_food"] = w.harvest.mean().item() / STEPS
            else:
                metrics["safe_food"] = w.harvest.mean().item() / STEPS
                metrics["safe_effort"] = w.effort.mean().item() / STEPS
        data[mode] = metrics
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--bundle", choices=SETTINGS)
    parser.add_argument("--worlds", type=int, default=4096)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if bool(args.bundle) == bool(args.paths):
        parser.error("Choose --bundle SETTING or one or more training checkpoints")
    states = (
        read_bundle()[args.bundle]
        if args.bundle
        else {Path(p).stem: json.loads(Path(p).read_text()) for p in args.paths}
    )
    print(
        json.dumps(
            {k: evaluate(load_brain(v), args.worlds) for k, v in states.items()},
            indent=2,
        )
    )
