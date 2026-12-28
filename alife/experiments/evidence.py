"""Fit sensory comparisons using only the outcomes of earlier encounters."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.experiments.archive import load, save
from alife.experiments.motion import DESIGNS
from alife.habitats.encounters import motion_channels, plan
from alife.neural.evidence import Evidence, PredictiveMemory

SEEDS = (153011, 153017, 153029, 153037, 153049, 153061, 153071, 153079)
MODES = ("adaptive", "fixed", "single")
TASK = DESIGNS["variable"]


@dataclass(frozen=True)
class Fit:
    batches: int = 500
    worlds: int = 256
    rate: float = 0.008
    steps: int = 12

    def __post_init__(self):
        if (
            min(self.batches, self.worlds) < 1
            or self.steps < 2
            or not 0 < self.rate < 1
        ):
            raise ValueError("Invalid encounter training schedule")


def spec(mode):
    if mode not in MODES:
        raise ValueError("Unknown set of comparisons")
    return (
        Evidence(TASK.feature_width, heads=1, width=32)
        if mode == "single"
        else Evidence(TASK.feature_width)
    )


def create(seed, mode):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return PredictiveMemory(spec(mode))


def measure(cfg, spectrum, velocity):
    """Same calibrated channels as a body at rest just before a contact."""
    present = torch.ones_like(spectrum[..., 0], dtype=torch.bool)
    return motion_channels(cfg, spectrum, velocity, torch.zeros_like(velocity), present)


def sequence(seed, index, cfg, worlds, steps):
    """One exogenously sampled contact per event, without an action."""
    stream = RandomStream(seed, "cpu", "evidence", str(index))
    task = replace(cfg, steps=steps, period=1, surfaces=1)
    draw = plan(task, Layout(worlds, 1, torch.device("cpu")), stream)
    visual, contact = (
        measure(task, draw[k], draw["plan.velocity"])
        for k in ("plan.material", "plan.touch")
    )
    positive = draw["plan.good"]
    return visual, contact, torch.stack([positive, ~positive], -1).float()


def train(mode, seed, fit):
    model = create(seed, mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=fit.rate)
    curve = []
    for i in range(fit.batches):
        x, y, z = sequence(seed, i, TASK, fit.worlds, fit.steps)
        estimate, _, _ = model.predict_sequence(x, y, z, fixed=mode == "fixed")
        loss = -(estimate.log() * z).sum(-1)[:, 1:].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        curve.append(loss.detach().item())
    return {
        "seed": seed,
        "mode": mode,
        "fit": asdict(fit),
        "task": asdict(TASK),
        "architecture": asdict(model.spec),
        "losses": curve,
        "parameters": {k: v.tolist() for k, v in model.state_dict().items()},
    }


def validate(data, mode, seed, fit=Fit()):
    model = create(seed, mode)
    losses = torch.tensor(data["losses"])
    if (
        data["task"] != asdict(TASK)
        or data["seed"] != seed
        or data["mode"] != mode
        or data["fit"] != asdict(fit)
        or data["architecture"] != asdict(model.spec)
        or losses.shape != (fit.batches,)
        or not losses.isfinite().all()
        or losses.min() < 0
    ):
        raise ValueError("Different predictor or calibration")
    state = {k: torch.tensor(v) for k, v in data["parameters"].items()}
    if not all(v.isfinite().all() for v in state.values()):
        raise ValueError("Nonfinite sensory weights")
    model.load_state_dict(state, strict=True)
    return model.eval()


def read(root, mode, seed, fit=Fit()):
    return validate(load(root / f"{mode}-{seed}.json.gz"), mode, seed, fit)


def study(out, *, seeds=SEEDS, modes=MODES, fit=Fit(), resume=False, audit=False):
    for seed in seeds:
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            existing = audit or (resume and path.exists())
            data = load(path) if existing else train(mode, seed, fit)
            validate(data, mode, seed, fit)
            if not existing:
                save(path, data)
            last = data["losses"][-25:]
            print(seed, mode, round(sum(last) / len(last), 5), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/evidence"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
