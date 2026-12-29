"""Recover the PyTorch steps of a particular run for a cross-host audit."""

import json
import sys

import torch

from alife.experiments import detours as d
from alife.experiments import evaluate_detours as e
from alife.experiments.archive import load
from alife.habitats.detour import build


@torch.inference_mode()
def tape(key, case, i):
    kind, raw = key.split("-")
    number = int(raw)
    if kind not in d.MIX or number not in d.PILOT + d.SEEDS or case not in e.CASES:
        raise ValueError("Unknown study condition")
    weights = load(d.path(d.ROOT, number, kind))["weights"]
    mode = case if case in e.PROBES else "intact"
    batch = e.field("deep" if mode != "intact" else case)
    if not 0 <= i < len(batch["start"]):
        raise ValueError("Unknown field")
    world = {k: v[i : i + 1] for k, v in batch.items()}
    net = torch.tensor(weights, dtype=torch.float64)
    engine = build(
        world,
        net,
        e.HORIZON,
        mode="intact" if mode == "no_recurrence" else mode,
        recurrent=mode != "no_recurrence",
    ).double()
    state = engine.start()
    trace = []
    for _ in range(e.HORIZON):
        pop = state.groups["walker"]
        b = pop.body
        step = engine(state)
        rec = step.records["walker"]
        trace.append(
            {
                "x": b["x"].item(),
                "y": b["y"].item(),
                "phi": b["phi"].item(),
                "bump": b["bump"].item(),
                "hidden": pop.memory["hidden"][0, 0].tolist(),
                "sensed": rec.observations["readings"][0, 0].tolist(),
                "turn": rec.actions["turn"].item(),
            }
        )
        state = step.state
        if rec.events["ate"].item() or rec.died.item():
            break
    return trace


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([tape(*args) for args in json.load(sys.stdin)], allow_nan=False))
