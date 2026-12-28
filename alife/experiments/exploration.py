"""Train one regulator per frozen sensory encoder on a plane."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.experiments import routes
from alife.experiments.archive import load, save
from alife.experiments.route_trials import ROOT
from alife.learning import exploration as learn
from alife.neural.exploration import DEFAULT, ExplorationRate

OUT = Path("runs/exploration/policies")
POLICIES = Path("results/exploration/policies")
OFFSET = 10000
SEEDS = tuple(x + OFFSET for x in routes.SEEDS)
FEATURES = DEFAULT.width + 2 * DEFAULT.outcomes + 2
ARCH = {"features": FEATURES, "hidden": 24, "frames": 3, "pools": 4}


def create(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return ExplorationRate(**ARCH)


def settings(seed, root, fit):
    if seed not in SEEDS:
        raise ValueError("Use an exploration seed with a frozen sensory fit")
    source = root / f"{seed - OFFSET}.json.gz"
    return {
        "seed": seed,
        "encoder": hashlib.sha256(source.read_bytes()).hexdigest(),
        "spec": asdict(DEFAULT),
        "fit": asdict(fit),
        "architecture": ARCH,
        "maintenance": learn.MAINTENANCE,
        "training_body": "plane",
    }


def train(seed, *, root=ROOT, fit=learn.FIT, device="cpu", graph=False, verbose=False):
    cfg = settings(seed, root, fit)
    mixture, model = routes.read(root, seed - OFFSET)
    regulator = create(seed)
    begin = monotonic()

    def report(point):
        if verbose:
            print(
                seed,
                point["batch"],
                *(
                    f"{k}={point[k]:.5f}"
                    for k in (
                        "reserve",
                        "late",
                        "supplied",
                        "rate",
                        "departure",
                        "gradient",
                    )
                ),
                "seconds",
                round(monotonic() - begin, 2),
                flush=True,
            )

    curve = learn.train(
        model,
        mixture,
        regulator,
        seed,
        fit=fit,
        device=device,
        graph=graph,
        callback=report,
    )
    return {
        "settings": cfg,
        "curve": curve,
        "weights": {k: v.detach().tolist() for k, v in regulator.named_parameters()},
    }


def validate(data, seed, *, root=ROOT, fit=learn.FIT):
    curve = data["curve"]
    rates = ("reserve", "late", "supplied", "rate", "uniform", "departure")
    names = {"batch", "policy", "critic", "entropy", "gradient", *rates}
    if (
        data["settings"] != settings(seed, root, fit)
        or [x["batch"] for x in curve]
        != [*range(learn.REPORT, fit.batches, learn.REPORT), fit.batches]
        or any(
            row.keys() != names
            or not all(0 <= row[k] <= 1 for k in rates)
            or row["departure"] > row["uniform"]
            or row["gradient"] < 0
            for row in curve
        )
        or not torch.tensor([list(row.values()) for row in curve]).isfinite().all()
    ):
        raise ValueError("Invalid exploration training record")
    regulator = create(seed)
    if data["weights"].keys() != dict(regulator.named_parameters()).keys():
        raise ValueError("Unexpected regulator parameters")
    with torch.no_grad():
        for key, param in regulator.named_parameters():
            x = torch.as_tensor(data["weights"][key], dtype=param.dtype)
            if x.shape != param.shape or not x.isfinite().all():
                raise ValueError("Invalid regulator weights")
            param.copy_(x)
    return regulator.eval()


def read(seed, *, policies=POLICIES, root=ROOT, fit=learn.FIT):
    data = load(policies / f"{seed}.json.gz")
    return validate(data["policy"], seed, root=root, fit=fit)


def study(
    out=OUT,
    *,
    seeds=SEEDS,
    root=ROOT,
    fit=learn.FIT,
    device="cpu",
    graph=False,
    audit=False,
    resume=False,
    reproduce=False,
):
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or set(seeds) - set(SEEDS)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Choose distinct exploration fits and one archive operation")
    for seed in seeds:
        path = out / f"{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            policy = load(path)["policy"]
            validate(policy, seed, root=root, fit=fit)
        if reproduce or not reuse:
            fresh = train(
                seed, root=root, fit=fit, device=device, graph=graph, verbose=True
            )
            validate(fresh, seed, root=root, fit=fit)
            if reproduce:
                if fresh != policy:
                    raise ValueError(
                        "Trained probabilities or optimization history changed"
                    )
            else:
                save(
                    path,
                    {
                        "policy": fresh,
                        "device": str(device),
                        "graph": graph,
                        "torch": str(torch.__version__),
                    },
                )
        print("verified", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true")
    group = parser.add_mutually_exclusive_group()
    for op in ("audit", "resume", "reproduce"):
        group.add_argument("--" + op, action="store_true")
    torch.set_num_threads(1)
    study(**vars(parser.parse_args()))
