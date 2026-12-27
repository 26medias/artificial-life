"""Train comparable private and recurrent controllers for continuous encounters."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import torch

from alife.core import Layout
from alife.habitats.encounters import Passage
from alife.learning.encounters import Course, NavigatorTrainer, batch
from alife.neural.navigation import Navigation, Navigator, budget, recurrent_match

SEEDS = (503, 509, 521, 523, 541)
METHODS = ("hybrid", "latent", "recurrent")


@dataclass(frozen=True)
class Fit:
    batches: int = 1000
    worlds: int = 256
    lr: float = 0.002
    max_norm: float = 1.0
    anchor: float = 0.2
    reconstruct: float = 0.025

    def __post_init__(self):
        if (
            min(self.batches, self.worlds, self.lr, self.max_norm) <= 0
            or min(self.anchor, self.reconstruct) < 0
        ):
            raise ValueError("Invalid learning configuration")


@lru_cache(None)
def design(name, channels, rays):
    if name not in METHODS:
        raise ValueError("Unknown controller")
    spec = Navigation(channels=channels, rays=rays)
    return recurrent_match(spec) if name == "recurrent" else spec


def train(method, seed, cfg, fit, device, *, graph=False, every=25, verbose=True):
    spec = design(method, cfg.feature_width, cfg.rays)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Navigator(spec).to(device)
    layout = Layout(fit.worlds, 1, next(model.parameters()).device)
    course = Course(cfg, device)
    trainer = NavigatorTrainer(
        model, fit, course, anchor=fit.anchor if method == "hybrid" else 0, graph=graph
    )
    info = {
        "seed": seed,
        "method": method,
        "world": asdict(cfg),
        "fit": asdict(fit),
        "device": str(device),
        "torch": str(torch.__version__),
        "graph": graph,
        "budget": budget(spec),
        "curve": [],
    }
    t0 = time.monotonic()
    history = []
    for i in range(fit.batches):
        data, draws = batch(cfg, layout, seed, i)
        values = trainer.update(data, draws, i)
        history.append(torch.stack(list(values.values())).detach())
        if (i + 1) % every == 0 or i + 1 == fit.batches:
            result = torch.stack(history).mean(0).cpu()
            if not result.isfinite().all():
                raise FloatingPointError(f"Invalid training values at update {i + 1}")
            point = {"batch": i + 1, **dict(zip(values, result.tolist(), strict=True))}
            info["curve"].append(point)
            if verbose:
                print(
                    seed,
                    method,
                    i + 1,
                    *[
                        round(point[k], 4)
                        for k in (
                            "net",
                            "gain",
                            "harm",
                            "effort",
                            "entropy",
                            "gradient",
                        )
                    ],
                    "s",
                    round(time.monotonic() - t0, 2),
                    "peak MiB",
                    round(torch.cuda.max_memory_allocated() / 2**20)
                    if layout.device.type == "cuda"
                    else 0,
                    flush=True,
                )
            history.clear()
    return model.cpu().eval(), info


def export(path, model, info):
    payload = {
        "format": "navigator-1",
        "spec": asdict(model.spec),
        "report": info,
        "parameters": {k: v.tolist() for k, v in model.state_dict().items()},
    }
    path.parent.mkdir(exist_ok=True, parents=True)
    archive = gzip.compress(
        json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(), mtime=0
    )
    pending = path.with_suffix(".pending")
    pending.write_bytes(archive)
    pending.replace(path)


def read(path, device="cpu", *, rays=None, greedy=False):
    payload = json.loads(gzip.decompress(path.read_bytes()))
    if payload["format"] != "navigator-1":
        raise ValueError("Unsupported movement policy")
    spec = Navigation(**payload["spec"])
    if rays is not None:
        spec = replace(spec, rays=rays)
    with torch.random.fork_rng(devices=[]):
        model = Navigator(spec, greedy=greedy)
    model.load_state_dict(
        {k: torch.tensor(v) for k, v in payload["parameters"].items()}
    )
    return model.to(device).eval(), payload["report"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--out", type=Path, default=Path("runs/navigation"))
    p.add_argument("--batches", type=int, default=Fit.batches)
    p.add_argument("--worlds", type=int, default=Fit.worlds)
    p.add_argument("--lr", type=float, default=Fit.lr)
    p.add_argument(
        "--prior", choices=("balanced", "independent", "clustered"), default="balanced"
    )
    p.add_argument("--steps", type=int, default=Passage.steps)
    p.add_argument("--every", type=int, default=25)
    args = p.parse_args()
    torch.set_num_threads(2)
    for seed in args.seeds:
        for method in args.methods:
            model, report = train(
                method,
                seed,
                Passage(steps=args.steps, prior=args.prior),
                Fit(worlds=args.worlds, batches=args.batches, lr=args.lr),
                args.device,
                graph=args.graph and args.device.startswith("cuda"),
                every=args.every,
            )
            export(args.out / f"{method}-{seed}.json.gz", model, report)
