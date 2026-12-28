"""Fit controllers for joint intake through a local chemical environment."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments.archive import load, save
from alife.habitats.signaling import Patch
from alife.learning.signaling import ClearingCourse, TraceTrainer, batch
from alife.neural.traces import TraceBrain, TraceSpec

SEEDS = (809, 811, 821, 823, 827, 829, 839, 853)


@dataclass(frozen=True)
class Fit:
    batches: int = 3000
    worlds: int = 512
    lr: float = 0.004
    max_norm: float = 1.0
    entropy: float = 0.003
    reconstruct: float = 0.01

    def __post_init__(self):
        if (
            min(self.batches, self.worlds, self.lr, self.max_norm) <= 0
            or min(self.entropy, self.reconstruct) < 0
        ):
            raise ValueError("Invalid training parameters")


def conditions():
    return {
        f"{reward}-{distance}-{price}": (
            Patch(distance=distance, cost=cost, isolated=reward == "isolated"),
            float(reward != "own"),
        )
        for distance in (1, 2, 3)
        for price, cost in (("paid", 0.008), ("free", 0.0))
        for reward in ("shared", "own", "isolated")
        if reward != "isolated" or distance != 2
    }


def train(name, seed, fit, device, *, graph=False, every=50, verbose=True):
    cfg, share = conditions()[name]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TraceBrain(TraceSpec()).to(device)
    layout = Layout(fit.worlds, 2, next(model.parameters()).device)
    course = ClearingCourse(cfg, device)
    trainer = TraceTrainer(model, fit, course, share=share, graph=graph)
    info = {
        "condition": name,
        "seed": seed,
        "share": share,
        "habitat": asdict(cfg),
        "fit": asdict(fit),
        "device": str(device),
        "torch": str(torch.__version__),
        "graph": graph,
        "parameters": sum(p.numel() for p in model.parameters()),
        "curve": [],
    }
    begun = time.monotonic()
    history = []
    for i in range(fit.batches):
        schedule, draws = batch(cfg, layout, seed, i)
        stats = trainer.update(schedule, draws, i)
        history.append(torch.stack(list(stats.values())).detach())
        if (i + 1) % every == 0 or i + 1 == fit.batches:
            means = torch.stack(history).mean(0).cpu()
            if not means.isfinite().all():
                raise FloatingPointError(
                    f"Invalid training values after {i + 1} updates"
                )
            point = {"batch": i + 1, **dict(zip(stats, means.tolist(), strict=True))}
            info["curve"].append(point)
            history.clear()
            if verbose and ((i + 1) % 500 == 0 or i + 1 == fit.batches):
                print(
                    seed,
                    name,
                    i + 1,
                    *[
                        round(point[k], 4)
                        for k in (
                            "exposed",
                            "neighbor",
                            "releases",
                            "return",
                            "gradient",
                        )
                    ],
                    "s",
                    round(time.monotonic() - begun, 2),
                    flush=True,
                )
    return model.cpu().eval(), info


def export(path, model, report):
    save(
        path,
        {
            "format": "traces-1",
            "spec": asdict(model.spec),
            "parameters": {k: v.tolist() for k, v in model.state_dict().items()},
            "report": report,
        },
    )


def read(path, device="cpu", *, greedy=False):
    data = load(path)
    if data["format"] != "traces-1":
        raise ValueError("Unknown tracer policy")
    with torch.random.fork_rng(devices=[]):
        model = TraceBrain(TraceSpec(**data["spec"]), greedy=greedy)
    model.load_state_dict({k: torch.tensor(v) for k, v in data["parameters"].items()})
    return model.to(device).eval(), data["report"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--graph", action="store_true")
    p.add_argument(
        "--conditions", nargs="+", choices=conditions(), default=list(conditions())
    )
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--out", type=Path, default=Path("runs/signaling"))
    p.add_argument("--batches", type=int, default=Fit.batches)
    p.add_argument("--worlds", type=int, default=Fit.worlds)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    fit = Fit(batches=args.batches, worlds=args.worlds)
    for seed in args.seeds:
        for name in args.conditions:
            path = args.out / f"{name}-{seed}.json.gz"
            if args.resume and path.exists():
                _, details = read(path)
                cfg, share = conditions()[name]
                if (
                    details["condition"],
                    details["seed"],
                    details["habitat"],
                    details["share"],
                    details["fit"],
                ) != (name, seed, asdict(cfg), share, asdict(fit)):
                    raise ValueError("Found an incompatible fit")
                continue
            policy, report = train(
                name,
                seed,
                fit,
                args.device,
                graph=args.graph and args.device.startswith("cuda"),
            )
            export(path, policy, report)
