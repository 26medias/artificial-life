"""Train matched moving bodies using three sources of episodic recall."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout
from alife.experiments import evidence
from alife.experiments.archive import load, save
from alife.experiments.navigation import Fit
from alife.learning.encounters import Course, NavigatorTrainer, batch
from alife.learning.optimization import fit_batches
from alife.neural.anticipation import Anticipator
from alife.neural.navigation import Navigation, Navigator

SOURCES = Path("results/evidence/policies")
SEEDS = tuple(i + 1000 for i in evidence.SEEDS)
MODES = ("adaptive", "fixed", "original")
FIT = Fit()
TASK = evidence.TASK


def create(seed, mode, sources=SOURCES, *, task=TASK):
    if mode not in MODES:
        raise ValueError("Unknown episodic pathway")
    spec = Navigation(channels=task.feature_width, rays=task.rays)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if mode == "original":
            return Navigator(spec)
        predictor = evidence.read(sources, mode, seed - 1000)
        return Anticipator(spec, predictor, fixed=mode == "fixed")


def settings(model, seed, mode, fit, task):
    state = model.initial(Layout(1, 1, next(model.parameters()).device), {})
    return {
        "seed": seed,
        "mode": mode,
        "projection": None if mode == "original" else seed - 1000,
        "task": asdict(task),
        "spec": asdict(model.spec),
        "fit": asdict(fit),
        "trainable": sum(v.numel() for v in model.parameters() if v.requires_grad),
        "frozen": sum(v.numel() for v in model.parameters() if not v.requires_grad),
        "private_bytes": sum(v.numel() * v.element_size() for v in state.values()),
    }


def train(
    seed, mode, device, *, sources=SOURCES, fit=FIT, task=TASK, graph=False, every=50
):
    model = create(seed, mode, sources, task=task).to(device)
    layout = Layout(fit.worlds, 1, next(model.parameters()).device)
    if graph and layout.device.type != "cuda":
        raise ValueError("Graph capture requires CUDA")
    course = Course(task, device)
    trainer = NavigatorTrainer(model, fit, course, anchor=fit.anchor, graph=graph)
    clock = monotonic()

    def log(point):
        print(
            seed,
            mode,
            point["batch"],
            *(
                round(point[k], 4)
                for k in ("net", "gain", "harm", "effort", "entropy", "gradient")
            ),
            "seconds",
            round(monotonic() - clock, 1),
            flush=True,
        )

    curve = fit_batches(
        trainer, lambda i: batch(task, layout, seed, i), every=every, callback=log
    )
    return {
        **settings(model, seed, mode, fit, task),
        "device": str(layout.device),
        "torch": str(torch.__version__),
        "graph": graph,
        "curve": curve,
        "weights": {k: v.tolist() for k, v in model.state_dict().items()},
    }


def validate(data, seed, mode, *, sources=SOURCES, fit=FIT, task=TASK):
    model = create(seed, mode, sources, task=task)
    expected = settings(model, seed, mode, fit, task)
    curve = data["curve"]
    if (
        any(data[k] != value for k, value in expected.items())
        or not curve
        or curve[-1]["batch"] != fit.batches
        or any(r["batch"] >= s["batch"] for r, s in zip(curve, curve[1:], strict=False))
        or curve[0]["batch"] < 1
        or not torch.tensor([list(r.values()) for r in curve]).isfinite().all()
    ):
        raise ValueError("Mismatched motion training settings")
    state = {k: torch.tensor(v) for k, v in data["weights"].items()}
    if not all(t.isfinite().all() for t in state.values()):
        raise ValueError("Nonfinite weights")
    for key, parameter in model.named_parameters():
        if not parameter.requires_grad and not torch.equal(parameter, state[key]):
            raise ValueError("Frozen predictor changed")
    model.load_state_dict(state, strict=True)
    return model.eval()


def read(root, mode, seed, *, device="cpu", sources=SOURCES, fit=FIT, task=TASK):
    data = load(root / f"{mode}-{seed}.json.gz")
    return validate(data, seed, mode, sources=sources, fit=fit, task=task).to(device)


def study(
    out,
    device="cpu",
    *,
    sources=SOURCES,
    fit=FIT,
    task=TASK,
    graph=False,
    resume=False,
    audit=False,
    seeds=SEEDS,
    modes=MODES,
):
    for seed in seeds:
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            if audit or (resume and path.exists()):
                read(out, mode, seed, sources=sources, fit=fit, task=task)
                continue
            data = train(
                seed, mode, device, sources=sources, fit=fit, task=task, graph=graph
            )
            validate(data, seed, mode, sources=sources, fit=fit, task=task)
            save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/anticipation"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
