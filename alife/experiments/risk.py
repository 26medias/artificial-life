"""Learn to survive encounters that can both feed and injure a moving body."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout
from alife.experiments import looming
from alife.experiments.appraisal import Fit
from alife.experiments.archive import load, save
from alife.habitats.encounters import Passage
from alife.habitats.risk import ContactLaw
from alife.learning.optimization import fit_batches
from alife.learning.risk import Course, Trainer, batch
from alife.neural.risk import MODES, AppraisedMotion, RiskSpec

ROOT = Path("results/looming/policies")
OUT = Path("runs/risk/policies")
SEEDS = tuple(x + 38000 for x in looming.SEEDS)
SCENE = Passage(
    steps=64,
    period=8,
    surfaces=4,
    side=8,
    rays=64,
    reach=2.2,
    launch=0.9,
    offset=0.22,
    slow=0.105,
    fast=0.155,
    cost=0.0,
)
LAW = ContactLaw()
PILOT = Fit(
    batches=400,
    worlds=128,
    lr=0.002,
    entropy=0.005,
    gamma=0.97,
    trace=0.9,
    reconstruct=0.0,
    predict=0.0,
)
FIT = replace(PILOT, batches=1200)
REPORT = 25


def create(seed, mode, *, root=ROOT, cfg=SCENE):
    if seed not in SEEDS or cfg.measure_speed:
        raise ValueError("Supply a paired visual encoder and no direct speed cue")
    eye = looming.read(root, "history", seed - 38000)
    if eye.spec.channels != cfg.channels:
        raise ValueError("Match the optical bands")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return AppraisedMotion(eye, RiskSpec(rays=cfg.rays), mode=mode)


def settings(model, seed, root, cfg, law, fit):
    eye = root / f"history-{seed - 38000}.json.gz"
    state = model.initial(Layout(1, 1, next(model.parameters()).device), {})
    return {
        "seed": seed,
        "mode": model.mode,
        "scene": asdict(cfg),
        "law": asdict(law),
        "model": asdict(model.spec),
        "fit": asdict(fit),
        "eye": hashlib.sha256(eye.read_bytes()).hexdigest(),
        "parameters": sum(x.numel() for x in model.parameters() if x.requires_grad),
        "private_bytes": sum(x.numel() * x.element_size() for x in state.values()),
    }


def weights(model):
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def train(
    seed,
    mode,
    *,
    root=ROOT,
    cfg=SCENE,
    law=LAW,
    fit=FIT,
    device="cpu",
    graph=False,
    verbose=False,
    checkpoint=None,
):
    """Optionally observe the network before training and after each report.

    The hook receives a batch count and the live module. Copy any values
    needed later without changing the module or its random streams.
    """
    model = create(seed, mode, root=root, cfg=cfg).to(device)
    layout = Layout(fit.worlds, 1, torch.device(device))
    if graph and layout.device.type != "cuda":
        raise ValueError("Graph training requires CUDA")
    if fit.predict or fit.reconstruct:
        raise ValueError("No auxiliary training targets in this experiment")
    course = Course(cfg, law, device)
    trainer = Trainer(model, fit, course, graph=graph)
    start = monotonic()

    if checkpoint is not None:
        checkpoint(0, model)

    def report(point):
        if checkpoint is not None:
            checkpoint(point["batch"], model)
        if verbose:
            print(
                seed,
                mode,
                point["batch"],
                *(
                    f"{k}={point[k]:.5f}"
                    for k in (
                        "lifetime",
                        "survived",
                        "meals",
                        "injuries",
                        "entropy",
                        "gradient",
                    )
                ),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )

    curve = fit_batches(
        trainer,
        lambda i: batch(cfg, law, layout, seed, i),
        every=REPORT,
        callback=report,
    )
    return {
        "settings": settings(model, seed, root, cfg, law, fit),
        "curve": curve,
        "weights": {k: v.detach().tolist() for k, v in weights(model).items()},
    }


def validate(data, seed, mode, *, root=ROOT, cfg=SCENE, law=LAW, fit=FIT):
    model = create(seed, mode, root=root, cfg=cfg)
    names = {
        "batch",
        "policy",
        "critic",
        "entropy",
        "gradient",
        "lifetime",
        "survived",
        "meals",
        "injuries",
    }
    curve = data["curve"]
    if (
        data["settings"] != settings(model, seed, root, cfg, law, fit)
        or [d["batch"] for d in curve]
        != [*range(REPORT, fit.batches, REPORT), fit.batches]
        or any(
            d.keys() != names
            or not (
                0 <= d["survived"] <= 1
                and 0 <= d["lifetime"] <= cfg.steps
                and 0 <= d["injuries"] <= d["meals"]
            )
            for d in curve
        )
        or not torch.tensor([list(d.values()) for d in curve]).isfinite().all()
        or data["weights"].keys() != weights(model).keys()
    ):
        raise ValueError("Invalid visual training record")
    with torch.no_grad():
        for k, v in weights(model).items():
            x = torch.as_tensor(data["weights"][k], dtype=v.dtype)
            if x.shape != v.shape or not x.isfinite().all():
                raise ValueError("Invalid controller weights")
            v.copy_(x)
    return model.eval()


def read(out, mode, seed, **options):
    return validate(
        load(out / f"{mode}-{seed}.json.gz")["policy"], seed, mode, **options
    )


def study(
    out=OUT,
    *,
    seeds=SEEDS,
    modes=MODES,
    device="cpu",
    graph=False,
    resume=False,
    reproduce=False,
    audit=False,
    **options,
):
    if sum((resume, reproduce, audit)) > 1 or any(
        not names or len(set(names)) != len(names) or set(names) - set(valid)
        for names, valid in ((seeds, SEEDS), (modes, MODES))
    ):
        raise ValueError("Use distinct training pairs and one archive operation")
    for seed in seeds:
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                policy = load(path)["policy"]
                validate(policy, seed, mode, **options)
            if not reuse or reproduce:
                new = train(
                    seed, mode, device=device, graph=graph, verbose=True, **options
                )
                validate(new, seed, mode, **options)
                if reproduce and new != policy:
                    raise ValueError(
                        "Training trajectory or private controller changed"
                    )
                if not reuse:
                    save(
                        path,
                        {
                            "policy": new,
                            "device": str(device),
                            "torch": str(torch.__version__),
                            "graph": graph,
                        },
                    )
            print("verified", seed, mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    group = parser.add_mutually_exclusive_group()
    for flag in ("audit", "reproduce", "resume"):
        group.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    args = vars(parser.parse_args())
    study(fit=PILOT if args.pop("pilot") else FIT, **args)
