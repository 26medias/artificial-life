"""Train a sensory controller to stay alive when meals can also injure it."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout
from alife.experiments.appraisal import Fit
from alife.experiments.archive import load, save
from alife.habitats.reserves import DEFAULT, Meal
from alife.learning.optimization import fit_batches
from alife.learning.reserves import Trainer, batch
from alife.neural.appraisal import Appraisal, AppraisalSpec

MODES = ("latent", "unfelt", "grounded", "immediate")
SEEDS = tuple(range(187101, 187109))
# Additional, independent fits for the population experiment only.
EXTRA = tuple(range(187109, 187117))
# A disjoint set for selection on the private reinforcement signal.
VALUATION = tuple(range(187117, 187133))
AVAILABLE = SEEDS + EXTRA + VALUATION
OUT = Path("runs/hunger")
FIT = Fit(batches=1200, worlds=384, gamma=0.97, trace=0.9, entropy=0.02)
MEAL = Meal()
REPORT = 50


def create(mode, seed, cfg=DEFAULT):
    if mode not in MODES:
        raise ValueError("Unknown access to internal measurements")
    control = "immediate" if mode == "immediate" else "latent"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Appraisal(AppraisalSpec(channels=cfg.channels), mode=control, internal=2)


def settings(model, seed, mode, cfg, meal, fit):
    return {
        "seed": seed,
        "mode": mode,
        "current": asdict(cfg),
        "meal": asdict(meal),
        "fit": asdict(fit),
        "network": asdict(model.spec),
        "internal": model.internal,
        "report": REPORT,
    }


def train(
    mode,
    seed,
    *,
    device="cpu",
    graph=False,
    cfg=DEFAULT,
    meal=MEAL,
    fit=FIT,
    verbose=False,
):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("Captured fitting needs CUDA")
    model = create(mode, seed, cfg).to(device)
    layout = Layout(fit.worlds, 1, next(model.parameters()).device)
    trainer = Trainer(model, fit, meal, mode=mode, graph=graph)
    t = monotonic()

    def report(row):
        print(
            seed,
            mode,
            row["batch"],
            *[
                f"{name}={row[name]:.5f}"
                for name in (
                    "lifetime",
                    "survivors",
                    "sampled",
                    "injured",
                    "error",
                    "gradient",
                )
            ],
            "seconds",
            round(monotonic() - t, 1),
            flush=True,
        )

    log = fit_batches(
        trainer,
        lambda i: batch(cfg, meal, layout, seed, i),
        every=REPORT,
        callback=report if verbose else None,
    )
    return {
        "settings": settings(model, seed, mode, cfg, meal, fit),
        "curve": log,
        "weights": {k: v.tolist() for k, v in model.state_dict().items()},
    }


def validate(data, mode, seed, *, cfg=DEFAULT, meal=MEAL, fit=FIT):
    model = create(mode, seed, cfg)
    if data["settings"] != settings(model, seed, mode, cfg, meal, fit):
        raise ValueError("Changed model, body or training distribution")
    log = data["curve"]
    expected = [*range(REPORT, fit.batches, REPORT), fit.batches]
    if [r["batch"] for r in log] != expected:
        raise ValueError("Incomplete training history")
    for row in log:
        if (
            not torch.isfinite(torch.tensor(list(row.values()))).all()
            or not 0 <= row["lifetime"] <= cfg.steps
            or not 0 <= row["injured"] <= row["sampled"] <= 1
            or not 0 <= row["survivors"] <= 1
        ):
            raise ValueError("Invalid survival diagnostics")
    original = model.state_dict()
    if original.keys() != data["weights"].keys():
        raise ValueError("Missing shared weights")
    fitted = {
        k: torch.tensor(data["weights"][k], dtype=x.dtype) for k, x in original.items()
    }
    buffers = dict(model.named_buffers())
    if any(
        x.shape != original[k].shape
        or not torch.isfinite(x).all()
        or (k in buffers and not torch.equal(x, original[k]))
        for k, x in fitted.items()
    ):
        raise ValueError("Changed kinetics or malformed parameters")
    model.load_state_dict(fitted)
    return model.eval()


def read(root, mode, seed, **options):
    return validate(
        load(root / f"{mode}-{seed}.json.gz")["policy"], mode, seed, **options
    )


def study(
    out=OUT,
    *,
    seeds=SEEDS,
    modes=MODES,
    device="cpu",
    graph=False,
    resume=False,
    audit=False,
    reproduce=False,
    cfg=DEFAULT,
    meal=MEAL,
    fit=FIT,
):
    if (
        not seeds
        or not modes
        or set(seeds) - set(AVAILABLE)
        or set(modes) - set(MODES)
        or len(set(seeds)) != len(seeds)
        or len(set(modes)) != len(modes)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Use distinct initializations and one archive operation")
    params = {"cfg": cfg, "meal": meal, "fit": fit}
    for seed in seeds:
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                policy = load(path)["policy"]
                validate(policy, mode, seed, **params)
            if not reuse or reproduce:
                new = train(
                    mode, seed, device=device, graph=graph, verbose=True, **params
                )
                validate(new, mode, seed, **params)
                if reproduce and policy != new:
                    raise ValueError("Changed fit or training trajectory")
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
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=AVAILABLE, default=SEEDS
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
