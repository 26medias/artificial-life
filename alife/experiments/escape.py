"""Train an organism to move from unsegmented spectral images and its own experience."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout
from alife.experiments import looming
from alife.experiments.archive import load, save
from alife.experiments.navigation import Fit
from alife.habitats.encounters import Passage
from alife.habitats.retina import SpectralEye
from alife.learning.encounters import Course, NavigatorTrainer, batch
from alife.learning.optimization import fit_batches
from alife.neural.navigation import Navigation
from alife.neural.retina import RetinalNavigator

SOURCES = Path("results/looming/policies")
SEEDS = tuple(k + 2000 for k in looming.SEEDS)
MODES = looming.MODES
TASK = Passage(
    steps=96,
    period=12,
    surfaces=5,
    side=8,
    rays=64,
    reach=2.2,
    launch=0.90,
    offset=0.26,
    fast=0.15,
    cost=0.016,
    prior="independent",
)
FIT = Fit(worlds=192)


def create(seed, mode, *, sources=SOURCES, task=TASK):
    if (
        mode not in MODES
        or task.measure_speed
        or task.channels != looming.CAMERA.channels
    ):
        raise ValueError("Use unaugmented spectral images and a fitted temporal eye")
    eye = looming.read(sources, mode, seed - 2000)
    spec = Navigation(
        channels=task.channels,
        rays=task.rays,
        latent=eye.spec.latent + eye.spec.horizon,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return RetinalNavigator(spec, eye, snapshot=mode == "snapshot")


def settings(model, seed, mode, sources, task, fit):
    source = sources / f"{mode}-{seed - 2000}.json.gz"
    state = model.initial(Layout(1, 1, next(model.parameters()).device), {})
    return {
        "seed": seed,
        "mode": mode,
        "task": asdict(task),
        "spec": asdict(model.spec),
        "fit": asdict(fit),
        "eye": hashlib.sha256(source.read_bytes()).hexdigest(),
        "trainable": sum(w.numel() for w in model.parameters() if w.requires_grad),
        "frozen": sum(w.numel() for w in model.parameters() if not w.requires_grad),
        "private_bytes": sum(v.numel() * v.element_size() for v in state.values()),
    }


def actor(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith("codec.")}


def train(
    seed, mode, device, *, sources=SOURCES, task=TASK, fit=FIT, graph=False, every=50
):
    model = create(seed, mode, sources=sources, task=task).to(device)
    layout = Layout(fit.worlds, 1, next(model.parameters()).device)
    if graph and layout.device.type != "cuda":
        raise ValueError("Training with graph capture needs a CUDA device")
    course = Course(task, device, sensor=SpectralEye)
    trainer = NavigatorTrainer(model, fit, course, anchor=fit.anchor, graph=graph)
    start = monotonic()

    def report(item):
        print(
            seed,
            mode,
            item["batch"],
            *[
                round(item[k], 4)
                for k in ("net", "gain", "harm", "effort", "grounding", "gradient")
            ],
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )

    curve = fit_batches(
        trainer, lambda i: batch(task, layout, seed, i), every=every, callback=report
    )
    return {
        **settings(model, seed, mode, sources, task, fit),
        "curve": curve,
        "device": str(layout.device),
        "graph": graph,
        "torch": str(torch.__version__),
        "weights": {k: v.tolist() for k, v in actor(model).items()},
    }


def validate(data, seed, mode, *, sources=SOURCES, task=TASK, fit=FIT):
    model = create(seed, mode, sources=sources, task=task)
    metadata = settings(model, seed, mode, sources, task, fit)
    return restore(model, data, metadata, fit.batches)


def restore(model, data, metadata, batches):
    """Load an actor only after checking training settings and its frozen eye."""
    curve = data["curve"]
    if (
        any(data.get(k) != v for k, v in metadata.items())
        or not curve
        or curve[0]["batch"] < 1
        or curve[-1]["batch"] != batches
        or any(x["batch"] >= y["batch"] for x, y in zip(curve, curve[1:], strict=False))
        or not torch.tensor([list(d.values()) for d in curve]).isfinite().all()
    ):
        raise ValueError("Mismatched training, eyes or actor settings")
    state = actor(model)
    if set(data["weights"]) != set(state):
        raise ValueError("Expected only the trainable brain and its fixed buffers")
    w = {k: torch.tensor(data["weights"][k], dtype=v.dtype) for k, v in state.items()}
    if not all(v.isfinite().all() for v in w.values()):
        raise ValueError("Nonfinite actor parameters")
    model.load_state_dict({**model.state_dict(), **w})
    return model.eval()


def read(root, mode, seed, *, device="cpu", sources=SOURCES, task=TASK, fit=FIT):
    data = load(root / f"{mode}-{seed}.json.gz")
    return validate(data, seed, mode, sources=sources, task=task, fit=fit).to(device)


def study(
    out,
    device="cpu",
    *,
    seeds=SEEDS,
    modes=MODES,
    sources=SOURCES,
    task=TASK,
    fit=FIT,
    graph=False,
    resume=False,
    audit=False,
):
    for seed in seeds:
        for mode in modes:
            dest = out / f"{mode}-{seed}.json.gz"
            if audit or (resume and dest.exists()):
                read(out, mode, seed, sources=sources, task=task, fit=fit)
                continue
            data = train(
                seed, mode, device, sources=sources, task=task, fit=fit, graph=graph
            )
            validate(data, seed, mode, sources=sources, task=task, fit=fit)
            save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/escape"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
