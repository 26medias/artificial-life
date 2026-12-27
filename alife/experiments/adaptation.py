"""Fit and export policies for sampling environments with changing consequences."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch

from alife.core import Layout, RandomStream
from alife.habitats.sampling import Trial, offered
from alife.learning.sampling import objective
from alife.neural.sites import SiteBrain, SiteSpec, budget, recurrent_match

METHODS = ("hybrid", "latent", "recurrent")
ALL_METHODS = (*METHODS, "wide")
SEEDS = (401, 409, 419, 421, 431)


@dataclass(frozen=True)
class Fit:
    batches: int = 600
    worlds: int = 384
    lr: float = 0.003
    anchor: float = 0.5
    prediction: float = 0.4
    max_norm: float = 1.0

    def __post_init__(self):
        if self.batches < 1 or self.worlds < 1 or self.lr <= 0 or self.max_norm <= 0:
            raise ValueError("Invalid fitting parameters")


@lru_cache(None)
def design(method, features):
    if method not in ALL_METHODS:
        raise ValueError("Choose a supported method")
    if method == "wide":
        return SiteSpec(features=features, working=204, modular=False)
    base = SiteSpec(features=features)
    return recurrent_match(base) if method == "recurrent" else base


def batch(layout, trial, seed, index):
    rng = RandomStream(seed, layout.device, "fit", str(index))
    schedule = offered(trial, layout, rng.fork("schedule"))
    draw = rng.fork("choices").uniform(trial.steps, *layout.shape, dtype=layout.dtype)
    return schedule, draw


def export(path, brain, report):
    """Portable plain-data checkpoint. Float32 values round-trip through JSON."""
    path = Path(path)
    data = {
        "format": 1,
        "spec": asdict(brain.spec),
        "report": report,
        "parameters": {k: v.tolist() for k, v in brain.state_dict().items()},
    }
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    path.write_bytes(gzip.compress(text.encode(), mtime=0))


def restore(path, device="cpu", *, greedy=False):
    data = json.loads(gzip.decompress(Path(path).read_bytes()))
    if data["format"] != 1:
        raise ValueError("Unknown policy format")
    with torch.random.fork_rng(devices=[]):
        brain = SiteBrain(SiteSpec(**data["spec"]), greedy=greedy)
    brain.load_state_dict({k: torch.tensor(v) for k, v in data["parameters"].items()})
    return brain.to(device).eval(), data["report"]


class Trainer:
    """Optional CUDA graph for a fixed-length differentiable trajectory.

    Schedules and draws are replaced in place. Graph replay overwrites the
    gradients created during capture. Adam runs outside the captured graph.
    """

    def __init__(self, brain, config, *, anchor=0.0, graph=False):
        self.brain = brain
        self.config = config
        self.optimizer = torch.optim.Adam(brain.parameters(), lr=config.lr)
        self.anchor = anchor
        self.use_graph = graph
        self.graph = None

    def backward(self, schedule, draws):
        loss, stats = objective(
            self.brain,
            schedule,
            draws,
            anchor=self.anchor,
            prediction=self.config.prediction,
        )
        loss.backward()
        return stats

    def update(self, schedule, draws, index):
        if self.use_graph and index >= 3:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                self.static = schedule
                self.draws = draws
                self.optimizer.zero_grad(set_to_none=True)
                with torch.cuda.graph(self.graph):
                    self.stats = self.backward(self.static, self.draws)
            else:
                self.static.copy_(schedule)
                self.draws.copy_(draws)
            self.graph.replay()
            stats = self.stats
        else:
            self.optimizer.zero_grad(set_to_none=True)
            stats = self.backward(schedule, draws)
        norm = torch.nn.utils.clip_grad_norm_(
            self.brain.parameters(), self.config.max_norm
        )
        self.optimizer.step()
        return {**stats, "gradient": norm.detach()}


def train(
    method, seed, config, trial, device, *, graph=False, log_every=50, verbose=True
):
    spec = design(method, trial.features)
    torch.manual_seed(seed)
    brain = SiteBrain(spec).to(device)
    device = next(brain.parameters()).device
    layout = Layout(config.worlds, 1, device)
    use_graph = graph and device.type == "cuda"
    trainer = Trainer(
        brain,
        config,
        anchor=config.anchor if method == "hybrid" else 0.0,
        graph=use_graph,
    )
    report = {
        "seed": seed,
        "method": method,
        "config": asdict(config),
        "trial": asdict(trial),
        "budget": budget(spec),
        "device": str(device),
        "torch": str(torch.__version__),
        "graph": use_graph,
        "curve": [],
    }
    start = time.perf_counter()
    accumulator = []
    for i in range(config.batches):
        schedule, draws = batch(layout, trial, seed, i)
        step = trainer.update(schedule, draws, i)
        accumulator.append(torch.stack(list(step.values())))
        if (i + 1) % log_every == 0 or i + 1 == config.batches:
            means = torch.stack(accumulator).mean(0).cpu()
            if not means.isfinite().all():
                raise FloatingPointError(
                    f"Nonfinite training statistics at batch {i + 1}"
                )
            point = {"batch": i + 1, **dict(zip(step, means.tolist(), strict=True))}
            report["curve"].append(point)
            if verbose:
                print(
                    method,
                    seed,
                    i + 1,
                    "net",
                    round(point["net"], 3),
                    "forecast",
                    round(point["forecast"], 3),
                    "entropy",
                    round(point["entropy"], 3),
                    "s",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
            accumulator = []
    return brain.cpu().eval(), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", choices=ALL_METHODS, nargs="+", default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/adaptation"))
    parser.add_argument("--batches", type=int, default=Fit.batches)
    parser.add_argument("--worlds", type=int, default=Fit.worlds)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = Fit(batches=args.batches, worlds=args.worlds)
    for seed in args.seeds:
        for method in args.methods:
            brain, report = train(
                method,
                seed,
                cfg,
                Trial(),
                args.device,
                graph=args.graph,
                log_every=args.log_every,
            )
            export(args.out / f"{method}-{seed}.json.gz", brain, report)
            if args.device.startswith("cuda"):
                print(
                    "peak MiB",
                    round(torch.cuda.max_memory_allocated() / 2**20),
                    flush=True,
                )


if __name__ == "__main__":
    main()
