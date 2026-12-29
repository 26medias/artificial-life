"""Ship sensors, parameters and chance draws, never actions, for the two bodies."""

import argparse
import base64
import json
import struct
import subprocess
from pathlib import Path

import torch

from alife.core import RandomStream
from alife.experiments import roaming as r
from examples.record_roaming import CASE, FIT, SEED, WORLD

WORLDS = 16
BATCH = r.DEFAULT.worlds
STEPS = r.DEFAULT.steps
WEIGHTS = Path("docs/feeding-brain.json")
HABITAT = Path("docs/bloom-data.json")
LAYERS = (
    "codec.0",
    "regulator.network.0",
    "regulator.network.2",
    "local.0",
    "intake",
)


def encode(values):
    data = struct.pack(f"<{values.numel()}f", *values.flatten().tolist())
    return base64.b64encode(data).decode("ascii")


def weights(model):
    params = model.state_dict()
    return {
        "type": "intake-immediate-v1",
        "seed": FIT,
        "layers": [
            {key: encode(params[f"{layer}.{key}"]) for key in ("weight", "bias")}
            for layer in LAYERS
        ],
    }


def habitats(model):
    sim = r.engine(model, CASE, "immediate")
    initial = r.Observer(sim.start(BATCH, seed=SEED), CASE, "immediate")
    assert (initial.stock == 5).all()
    # Make the random tensors at their full study shape before taking a slice.
    noise, draws = [], []
    for t in range(STEPS):
        rng = RandomStream(SEED, "cpu", "step", str(t), "populations", "bodies")
        noise.append(
            0.025 * rng.fork("sensor").fork("measurement").normal(BATCH, 1, 4, 6)
        )
        draws.append(rng.fork("controller").uniform(BATCH, 1))
    return {
        "version": 1,
        "seed": SEED,
        "steps": STEPS,
        "example": WORLD,
        "worlds": [
            {
                "position": initial.position[i, 0].tolist(),
                "offsets": initial.offsets[i, 0].tolist(),
                "stores": initial.before[i, 0].tolist(),
                "texture": encode(initial.texture[i]),
                "harmless": initial.safe[i].int().tolist(),
                "noise": encode(torch.stack([x[i] for x in noise])),
                "draws": encode(torch.stack([x[i] for x in draws])),
            }
            for i in range(WORLDS)
        ],
    }


def reference(model, setting, arm, change=None):
    """Generate validation samples with the original engine and full batch."""
    sim = r.engine(model, setting, arm)
    other = r.engine(
        model, setting, "immediate_blocked" if arm == "immediate" else "immediate"
    )
    return histories(sim, other, change)


def histories(sim, other=None, change=None):
    """Only record measurements from steps taken while the animal was alive."""
    state = sim.start(BATCH, seed=SEED)
    rows = [[] for _ in range(WORLDS)]
    for t in range(STEPS):
        step = (other if t == change else sim)(state)
        record = step.records["bodies"]
        live = state.groups["bodies"].alive[:WORLDS, 0]
        for i in live.nonzero().flatten().tolist():
            signal = record.signals
            event = record.events
            rows[i].append(
                {
                    "action": int(record.actions["intake"][i, 0]),
                    "probabilities": signal["probability"][i, 0].tolist(),
                    "levels": signal["levels"][i, 0].tolist(),
                    "recall": signal["recall"][i, 0].tolist(),
                    "sites": record.observations["sites"][i, 0].tolist(),
                    "received": event["received"][i, 0].item(),
                    "damage": event["damage"][i, 0].item(),
                    "after": event["after"][i, 0].tolist(),
                    "contact": event["contact"][i, 0].tolist(),
                    "alive": bool(step.state.groups["bodies"].alive[i, 0]),
                }
            )
        state = step.state
    return rows


@torch.inference_mode()
def export(check=False):
    torch.set_num_threads(1)
    model = r.h.read(r.ROOT, "immediate", FIT)
    for path, data in [(WEIGHTS, weights(model)), (HABITAT, habitats(model))]:
        contents = json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
        if check:
            if path.read_text() != contents:
                raise ValueError(f"Export differs from {path}")
        else:
            path.write_text(contents)
    if check:
        cases = [
            {
                "options": {
                    "walk": not anchor,
                    "growth": growth,
                    "recall": arm == "immediate",
                },
                "change": change,
                "expected": reference(model, name, arm, change),
            }
            for name, (anchor, growth, bodies) in r.SETTINGS.items()
            if bodies == 1
            for arm in ("immediate", "immediate_blocked")
            for change in (None, 4, 5)
        ]
        subprocess.run(
            ["node", "tools/check_bloom.cjs"],
            input=json.dumps(cases, allow_nan=False).encode(),
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify files and compare live JavaScript with PyTorch",
    )
    export(parser.parse_args().check)
