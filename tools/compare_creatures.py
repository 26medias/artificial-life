"""Compare private state and outputs on new sequential inputs in three runtimes."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments import disposition as d
from alife.neural.disposition import Disposition
from alife.spatial import normalize
from tools import export_creatures


def frames(seed, count):
    """Dark intervals, frequent touches, ambiguous sources, repeated keys and new ones."""
    rng = RandomStream(seed, "cpu", "host", "comparison")
    palette = normalize(rng.normal(15, 6))
    links = rng.normal(18).clamp(-1.5, 1.5)
    for step in range(count):
        labels = torch.floor(rng.uniform(64) * 15).long()
        image = palette[labels] + 0.035 * rng.normal(64, 6)
        image[rng.uniform(64) < (1 if step % 11 == 0 else 0.35)] = 0
        touch = palette[step % 15] if step % 3 else torch.zeros(6)
        feedback = [(step % 5 != 1) + int(step % 13 == 0), int(step % 5 in (1, 2))]
        if step % 3 == 0:
            feedback = [0, 0]
        yield {
            "obs": {
                "spectrum": image.flatten().tolist(),
                "feedback": feedback,
                "lastTouch": touch.tolist(),
                "internal": rng.uniform(2).tolist(),
            },
            "options": {
                "draw": rng.uniform(1).item(),
                "diagnostics": True,
                "connections": links.tolist() if step % 7 else None,
                "blockRecall": step % 8 == 6,
            },
        }


@torch.inference_mode()
def compare(seed, inputs):
    path = Path(__file__).with_suffix(".cjs")
    payload = {"seed": seed, "frames": inputs}
    result = json.loads(
        subprocess.check_output(
            ["node", str(path)], input=json.dumps(payload), text=True
        )
    )
    brain = Disposition(d.n.r.read(d.n.POLICIES, "buffered", seed))
    memory = brain.initial(Layout(1, 1, torch.device("cpu")), {})
    errors = {}

    def check(key, observed, expected, tol=1e-4):
        a, b = torch.tensor(observed, dtype=torch.float64), expected.flatten().double()
        error = float((a - b).abs().max())
        if not error <= tol or a.shape != b.shape:
            raise ValueError(f"{seed} step {tick} {key} error {error} exceeds {tol}")
        errors[key] = max(errors.get(key, 0.0), error)

    for tick, (frame, actual) in enumerate(zip(inputs, result, strict=True)):
        sensor, options = frame["obs"], frame["options"]

        def tensor(x):
            return torch.tensor(x, dtype=torch.float32).reshape(1, 1, -1)

        obs = {
            "spectrum": tensor(sensor["spectrum"]).reshape(1, 1, 64, 6),
            "last_touch": tensor(sensor["lastTouch"]),
            "internal": tensor(sensor["internal"]),
            "feedback": tensor(sensor["feedback"]),
        }
        outcome = brain.step(
            obs,
            memory,
            links=tensor(options["connections"] or [0] * 18).reshape(1, 1, 3, 6),
            intervention="no_recall" if options["blockRecall"] else "intact",
            draw=tensor(options["draw"]).reshape(1, 1),
        )
        memory = outcome.memory
        signals = outcome.signals
        if actual["action"] != int(outcome.actions["motor"]):
            raise ValueError(f"{seed} step {tick} different motor")
        for j, k in (
            ("attention", "attention"),
            ("glandAttention", "gland_attention"),
            ("drive", "drive"),
            ("logits", "logits"),
            ("records", "recall"),
            ("bias", "offset"),
        ):
            check(k, actual[j], signals[k])
        check(
            "probabilities",
            actual["probabilities"],
            signals["logits"].softmax(-1),
            3e-5,
        )
        for k in ("pool", "history"):
            check(k, actual[k], memory[k])
        if len(actual["book"]) != int(memory["occupied"].sum()):
            raise ValueError("Different private memory count")
        for i, record in enumerate(actual["book"]):
            check("keys", record["key"], memory["keys"][0, 0, i])
            check("effects", record["effect"], memory["effects"][0, 0, i], 0)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=96)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use a positive number of steps")
    errors = {}
    for seed in d.SEEDS:
        if export_creatures.build(seed) != export_creatures.load(
            export_creatures.OUT / f"{seed}.json"
        ):
            raise ValueError("Changed brain export")
        row = compare(seed, list(frames(seed + 259200, args.steps)))
        for k, v in row.items():
            errors[k] = max(v, errors.get(k, 0.0))
        print(seed, args.steps, "actions matched", flush=True)
    print("Max absolute differences", {k: float(f"{v:.3g}") for k, v in errors.items()})


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
