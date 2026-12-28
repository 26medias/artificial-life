"""Train a motor only in light, retaining frozen paired sensory encoders."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout
from alife.experiments import coincidence as c
from alife.experiments import escape
from alife.experiments.archive import load, save
from alife.learning.encounters import NavigatorTrainer, batch
from alife.learning.optimization import fit_batches
from alife.learning.vapor import TrailCourse
from alife.neural.recall import Mobility, RecallNavigator

SOURCES = Path("results/coincidence/encoders")
SEEDS = tuple(seed + 1000 for seed in c.SEEDS)
TASK = escape.TASK
FIT = replace(escape.FIT, reconstruct=0.0)
ENCODER = c.Training()


def create(seed, *, sources=SOURCES, encoder=ENCODER, task=TASK, sites=c.SCENE.sites):
    if task.channels != c.SCENE.window.channels or task.measure_speed:
        raise ValueError("Require compatible spectral receptors")
    codec = c.read(sources, seed - 1000, "together", fit=encoder)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return RecallNavigator(codec, Mobility(rays=task.rays, sites=sites))


def settings(model, seed, fit, task, sources):
    source = sources / f"together-{seed - 1000}.json.gz"
    state = model.initial(Layout(1, 1, next(model.parameters()).device), {})
    return {
        "seed": seed,
        "sense": "light",
        "fit": asdict(fit),
        "task": asdict(task),
        "spec": asdict(model.spec),
        "encoders": hashlib.sha256(source.read_bytes()).hexdigest(),
        "trainable": sum(v.numel() for v in model.parameters() if v.requires_grad),
        "frozen": sum(v.numel() for v in model.parameters() if not v.requires_grad),
        "private_bytes": sum(v.numel() * v.element_size() for v in state.values()),
    }


def train(
    seed,
    *,
    sources=SOURCES,
    fit=FIT,
    task=TASK,
    device="cpu",
    graph=False,
    encoder=ENCODER,
    every=50,
):
    model = create(seed, sources=sources, encoder=encoder, task=task).to(device)
    layout = Layout(fit.worlds, 1, next(model.parameters()).device)
    if graph and layout.device.type != "cuda":
        raise ValueError("CUDA graph training requires a CUDA device")
    if fit.reconstruct != 0:
        raise ValueError("Frozen reconstruction is not a motor loss")
    trainer = NavigatorTrainer(
        model, fit, TrailCourse(task, device), anchor=fit.anchor, graph=graph
    )
    start = monotonic()

    def report(row):
        print(
            seed,
            row["batch"],
            *[round(row[k], 5) for k in ("net", "gain", "harm", "effort", "gradient")],
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )

    curve = fit_batches(
        trainer, lambda i: batch(task, layout, seed, i), every=every, callback=report
    )
    return {
        **settings(model, seed, fit, task, sources),
        "device": str(layout.device),
        "torch": str(torch.__version__),
        "graph": graph,
        "curve": curve,
        "weights": {k: v.tolist() for k, v in escape.actor(model).items()},
    }


def validate(data, seed, *, sources=SOURCES, fit=FIT, task=TASK, encoder=ENCODER):
    model = create(seed, sources=sources, encoder=encoder, task=task)
    return escape.restore(
        model, data, settings(model, seed, fit, task, sources), fit.batches
    )


def read(root, seed, *, device="cpu", **kwargs):
    return validate(load(root / f"motor-{seed}.json.gz"), seed, **kwargs).to(device)


def study(
    out,
    *,
    sources=SOURCES,
    seeds=SEEDS,
    fit=FIT,
    task=TASK,
    device="cpu",
    graph=False,
    resume=False,
    audit=False,
    encoder=ENCODER,
):
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Use distinct motor seeds")
    params = {"sources": sources, "fit": fit, "task": task, "encoder": encoder}
    for seed in seeds:
        path = out / f"motor-{seed}.json.gz"
        if audit or (resume and path.exists()):
            read(out, seed, **params)
        else:
            data = train(seed, device=device, graph=graph, **params)
            validate(data, seed, **params)
            save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/nocturnal"))
    p.add_argument("--sources", type=Path, default=SOURCES)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
