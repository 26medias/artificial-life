"""Train a consumer on its own intake after seeing a resource used by another."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout
from alife.experiments.adaptation import restore
from alife.experiments.archive import load, save
from alife.habitats.shared_patch import Patch
from alife.learning.observation import batch, objective
from alife.learning.optimization import TrajectoryOptimizer, fit_batches
from alife.neural.field_memory import FieldSpec
from alife.neural.sites import FieldPolicy, SiteBrain, SiteSpec, recurrent_match

ROOT = Path("results/adaptation/policies")
METHODS = ("field", "hybrid", "recurrent")
SEEDS = (143011, 143021, 143039, 143053, 143069, 143081)
PILOT = 143003
MODEL = 401


@dataclass(frozen=True)
class Fit:
    batches: int = 900
    worlds: int = 512
    lr: float = 0.003
    max_norm: float = 1.0
    entropy: float = 0.008
    discount: float = 0.97
    trace: float = 0.90
    prediction: float = 0.3
    reconstruction: float = 0.08

    def __post_init__(self):
        if (
            not all(math.isfinite(x) for x in vars(self).values())
            or min(self.batches, self.worlds) < 1
            or min(self.lr, self.max_norm) <= 0
            or min(self.entropy, self.prediction, self.reconstruction) < 0
            or not 0 <= self.discount <= 1
            or not 0 <= self.trace <= 1
        ):
            raise ValueError("Invalid optimization settings")


@lru_cache(None)
def spec(method, bands):
    base = SiteSpec(features=bands + 1)
    if method not in METHODS:
        raise ValueError("Unknown observer")
    return recurrent_match(base) if method == "recurrent" else base


def create(method, seed, cfg, device):
    design = spec(method, cfg.bands)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if method == "field":
            brain = FieldPolicy(design, FieldSpec(design.features))
        else:
            brain = SiteBrain(design)
    return brain.to(device)


def resident(root, seed, device):
    path = root / f"hybrid-{seed}.json.gz"
    brain, report = restore(path, device)
    if report["seed"] != seed or report["method"] != "hybrid":
        raise ValueError("Wrong pre-trained consumer")
    return brain.requires_grad_(False), sha256(path.read_bytes()).hexdigest()


def dimensions(net):
    memory = net.initial(Layout(1, 1, next(net.parameters()).device), {})
    return {
        "parameters": sum(p.numel() for p in net.parameters()),
        "private_bytes": sum(x.numel() * x.element_size() for x in memory.values()),
        "site": asdict(net.spec),
        "field": asdict(net.field_memory.spec)
        if isinstance(net, FieldPolicy)
        else None,
    }


class Trainer(TrajectoryOptimizer):
    def __init__(self, visitor, resident, cfg, fit, *, graph):
        super().__init__(visitor, fit, graph=graph)
        self.resident = resident
        self.cfg = cfg

    def backward(self, schedule, draws):
        loss, stats = objective(
            self.cfg, schedule, draws, self.resident, self.brain, self.config
        )
        loss.backward()
        return stats


def restore_observer(path, method, seed, device="cpu"):
    record = load(path)
    info = record["settings"]
    if (
        info["fit"] != seed
        or info["method"] != method
        or record["format"] != "observation-1"
    ):
        raise ValueError("Wrong observer")
    net = create(method, seed, Patch(**info["patch"]), device)
    state = net.state_dict()
    net.load_state_dict(
        {
            k: torch.tensor(v, dtype=state[k].dtype)
            for k, v in record["parameters"].items()
        }
    )
    if info["dimensions"] != dimensions(net) or any(
        not x.isfinite().all() for x in net.parameters()
    ):
        raise ValueError("Network mismatch or invalid parameters")
    return net.eval(), info


def train(
    method, seed, cfg, fit, root, out, device, *, graph=False, resume=False, every=100
):
    actor, digest = resident(root, MODEL, device)
    net = create(method, seed, cfg, device)
    path = out / f"{method}-{seed}.json.gz"
    info = {
        "method": method,
        "fit": seed,
        "dimensions": dimensions(net),
        "teacher": MODEL,
        "source": digest,
        "patch": asdict(cfg),
        "training": asdict(fit),
    }
    if resume and path.exists():
        model, prior = restore_observer(path, method, seed, device)
        if info != prior:
            raise ValueError("Incompatible training run")
        return model
    layout = Layout(fit.worlds, 1, next(net.parameters()).device)
    if graph and layout.device.type != "cuda":
        raise ValueError("Graph capture requires CUDA")
    trainer = Trainer(net, actor, cfg, fit, graph=graph)
    start = monotonic()

    def show(row):
        print(
            method,
            seed,
            row["batch"],
            "first",
            round(row["first"], 4),
            "last",
            round(row["later"], 4),
            "grad",
            round(row["gradient"], 3),
            "seconds",
            round(monotonic() - start, 2),
            flush=True,
        )

    curve = fit_batches(
        trainer, lambda i: batch(cfg, layout, seed, i), every=every, callback=show
    )
    save(
        path,
        {
            "format": "observation-1",
            "settings": info,
            "graph": graph,
            "curve": curve,
            "device": str(layout.device),
            "torch": str(torch.__version__),
            "parameters": {k: x.tolist() for k, x in net.state_dict().items()},
        },
    )
    return net.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/observation/policies"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--batches", type=int, default=Fit.batches)
    p.add_argument("--worlds", type=int, default=Fit.worlds)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args()
    for seed in opts.seeds:
        for method in opts.methods:
            train(
                method,
                seed,
                Patch(),
                Fit(batches=opts.batches, worlds=opts.worlds),
                opts.root,
                opts.out,
                opts.device,
                graph=opts.graph,
                resume=opts.resume,
            )
