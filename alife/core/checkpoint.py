"""Tick-boundary checkpoints. Rebuild trusted code separately from its data."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch

from .runtime import Engine
from .state import State

VERSION = 1


def signature(engine: Engine) -> dict:
    return {
        "populations": {name: spec.capacity for name, spec in engine.groups.items()},
        "modules": {
            name: f"{type(m).__module__}.{type(m).__qualname__}"
            for name, m in engine.named_modules()
        },
        "training": {name: m.training for name, m in engine.named_modules()},
        "dtype": str(engine._reference.dtype),
    }


def save(path: str | Path, engine: Engine, state: State, *, recipe: dict) -> None:
    """Save sufficient state for inference/replay, including the shared weights.

    The recipe must describe experiment-specific constants not stored as
    tensors. It is checked again on load. Optimizer state is external.
    """
    payload = {
        "version": VERSION,
        "signature": signature(engine),
        "recipe": json.dumps(recipe, sort_keys=True, allow_nan=False),
        "weights": engine.state_dict(),
        "state": state.tensors(),
    }
    dest = Path(path)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)


def load(path: str | Path, engine: Engine, *, recipe: dict) -> State:
    """Restore into a supplied engine. Check version, configuration and layout."""
    data = torch.load(path, map_location=engine._reference.device, weights_only=True)
    if data["version"] != VERSION:
        raise ValueError("Unsupported checkpoint version")
    if data["recipe"] != json.dumps(recipe, sort_keys=True, allow_nan=False):
        raise ValueError("The experiment recipe differs from the checkpoint")
    if data["signature"] != signature(engine):
        raise ValueError("The supplied engine does not match this checkpoint")
    state = State.from_tensors(data["state"])
    if state.groups.keys() != engine.groups.keys() or state.tick < 0:
        raise ValueError("Invalid population or tick")
    for key, layout in engine.layouts(state.worlds).items():
        if state.groups[key].uid.shape != layout.shape:
            raise ValueError(f"Invalid slot layout for {key}")
    engine.load_state_dict(data["weights"], strict=True)
    return state
