"""Learn from another body's visible change before the first personal contact."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.experiments.archive import load, save
from alife.habitats.witness import DEFAULT
from alife.learning import witness as learn
from alife.neural.aperture import Aperture
from alife.neural.transitions import TraceSpec

SEEDS = tuple(range(237101, 237113))
OUT = Path("runs/witness/policies")
POLICIES = Path("results/witness/policies")
SPEC = TraceSpec()


def create(seed, scene=DEFAULT, spec=SPEC, *, radius=0):
    if scene.bands != spec.channels:
        raise ValueError("Match the network inputs to the receptor bands")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Aperture(scene.rays, spec, radius=radius)


def settings(seed, scene, spec, fit, *, radius=0):
    if type(seed) is not int or not 0 < seed < 2**31:
        raise ValueError("Expected a valid observer training seed")
    # The first development archive predates paired sampling.
    schedule = asdict(fit)
    if not fit.paired:
        del schedule["paired"]
    return {
        "seed": seed,
        "scene": asdict(scene),
        "spec": asdict(spec),
        "fit": schedule,
        **({"radius": radius} if radius else {}),
    }


def train(
    seed,
    *,
    scene=DEFAULT,
    spec=SPEC,
    fit=learn.FIT,
    radius=0,
    device="cpu",
    graph=False,
    verbose=False,
):
    cfg = settings(seed, scene, spec, fit, radius=radius)
    brain = create(seed, scene, spec, radius=radius)
    start = monotonic()

    def report(row):
        if verbose:
            print(
                seed,
                row["batch"],
                *(
                    f"{k}={row[k]:.5f}"
                    for k in (
                        "net",
                        "gain",
                        "damage",
                        "open",
                        "error",
                        "entropy",
                        "gradient",
                    )
                ),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )

    curve = learn.train(
        brain, seed, scene=scene, fit=fit, device=device, graph=graph, callback=report
    )
    return {
        "settings": cfg,
        "curve": curve,
        "weights": {k: p.detach().tolist() for k, p in brain.named_parameters()},
    }


def validate(data, seed, *, scene=DEFAULT, spec=SPEC, fit=learn.FIT, radius=0):
    if data["settings"] != settings(seed, scene, spec, fit, radius=radius):
        raise ValueError("Wrong observation or training settings")
    rows = data["curve"]
    fields = {
        "batch",
        "policy",
        "entropy",
        "error",
        "net",
        "gain",
        "damage",
        "open",
        "gradient",
    }
    if (
        [r["batch"] for r in rows]
        != [*range(learn.REPORT, fit.batches, learn.REPORT), fit.batches]
        or any(
            set(r) != fields
            or not all(0 <= r[k] <= 1 for k in ("gain", "damage", "open"))
            or not 0 <= r["entropy"] <= 0.694
            or min(r["error"], r["gradient"]) < 0
            or abs(r["gain"] + r["damage"] - r["open"]) > 1e-6
            or abs(r["gain"] - r["damage"] - r["net"]) > 1e-6
            for r in rows
        )
        or not torch.tensor([list(row.values()) for row in rows]).isfinite().all()
    ):
        raise ValueError("Invalid training curve")
    brain = create(seed, scene, spec, radius=radius)
    weights = data["weights"]
    if set(weights) != dict(brain.named_parameters()).keys():
        raise ValueError("Missing or extra weights")
    with torch.no_grad():
        for key, param in brain.named_parameters():
            x = torch.as_tensor(weights[key], dtype=param.dtype)
            if x.shape != param.shape or not x.isfinite().all():
                raise ValueError("Invalid observer weights")
            param.copy_(x)
    return brain.eval()


def read(seed, *, policies=POLICIES, **kwargs):
    return validate(load(policies / f"{seed}.json.gz")["policy"], seed, **kwargs)


def study(
    out=OUT,
    *,
    seeds=SEEDS,
    registry=SEEDS,
    radius=0,
    scene=DEFAULT,
    spec=SPEC,
    fit=learn.FIT,
    device="cpu",
    graph=False,
    resume=False,
    audit=False,
    reproduce=False,
):
    if (
        not seeds
        or set(seeds) - set(registry)
        or len(seeds) != len(set(seeds))
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Choose distinct fits and one archive operation")
    cfg = {"scene": scene, "spec": spec, "fit": fit, "radius": radius}
    for seed in seeds:
        path = out / f"{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            original = load(path)["policy"]
            validate(original, seed, **cfg)
        if not reuse or reproduce:
            current = train(seed, device=device, graph=graph, verbose=True, **cfg)
            validate(current, seed, **cfg)
            if reproduce and current != original:
                raise ValueError("Learned parameters or training curve changed")
            if not reuse:
                save(
                    path,
                    {
                        "policy": current,
                        "graph": graph,
                        "device": str(device),
                        "torch": str(torch.__version__),
                    },
                )
        print("verified", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--paired", action="store_true")
    group = parser.add_mutually_exclusive_group()
    for op in ("audit", "resume", "reproduce"):
        group.add_argument("--" + op, action="store_true")
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    fit = learn.PAIRED if args.pop("paired") else learn.FIT
    study(fit=fit, **args)
