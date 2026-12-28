"""Train shared control of private synaptic retention in changing bodies."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.experiments.archive import load, save
from alife.experiments.motor_course import Isolated, RetentionTrainer
from alife.experiments.motor_learning import Habitat
from alife.experiments.regulated_motor import RegulatedLearner, Regulation

SEEDS = (119023, 119041, 119053, 119069, 119081, 119093, 119107, 119123)
KINDS = ("leaky", "direct", "fitted")
FORMAT = "regulated-motor-1"


@dataclass(frozen=True)
class Fit:
    steps: int = 256
    worlds: int = 384
    batches: int = 320
    lr: float = 0.009
    max_norm: float = 1
    reconstruct: float = 0.025

    def __post_init__(self):
        if (
            self.steps < 4
            or min(self.worlds, self.batches, self.lr, self.max_norm) <= 0
            or self.reconstruct < 0
            or any(not math.isfinite(v) for v in vars(self).values())
        ):
            raise ValueError("Invalid regulation fit")


def initialize(kind, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return RegulatedLearner(Regulation(kind=kind))


def train(kind, seed, fit, device, *, graph=False, every=20):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("Graph replay requires CUDA")
    start = monotonic()
    brain = initialize(kind, seed).to(device)
    body = Habitat()
    course = Isolated(body, device)
    trainer = RetentionTrainer(brain, fit, course, graph=graph)
    report = {
        "kind": kind,
        "seed": seed,
        "fit": asdict(fit),
        "body": asdict(body),
        "device": str(device),
        "graph": graph,
        "torch": str(torch.__version__),
        "parameters": sum(p.numel() for p in brain.parameters()),
        "curve": [],
    }
    rows = []
    for i in range(fit.batches):
        tape, draws = course.batch(fit.worlds, fit.steps, seed, i)
        stats = trainer.update(tape, draws, i)
        rows.append(torch.stack(list(stats.values())).detach())
        if (i + 1) % every == 0 or i + 1 == fit.batches:
            x = torch.stack(rows).mean(0).cpu()
            if not x.isfinite().all():
                raise FloatingPointError("Nonfinite training diagnostic")
            point = {"batch": i + 1, **dict(zip(stats, x.tolist(), strict=True))}
            report["curve"].append(point)
            print(
                seed,
                kind,
                i + 1,
                *[
                    round(point[k], 6)
                    for k in (
                        "net",
                        "late",
                        "retention",
                        "spread",
                        "reconstruction",
                        "gradient",
                    )
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
            rows.clear()
    return brain.cpu().eval(), report


def write(path, brain, info):
    save(
        path,
        {
            "format": FORMAT,
            "report": info,
            "weights": {k: v.tolist() for k, v in brain.named_parameters()},
        },
    )


def read(path, device="cpu", *, expected=None):
    data = load(path)
    info = data["report"]
    kind, seed, fit = info["kind"], info["seed"], Fit(**info["fit"])
    if (
        data["format"] != FORMAT
        or kind not in KINDS
        or info["body"] != asdict(Habitat())
        or expected is not None
        and (kind, seed, fit) != expected
        or not info["curve"]
        or info["curve"][-1]["batch"] != fit.batches
        or not all(math.isfinite(v) for point in info["curve"] for v in point.values())
    ):
        raise ValueError("Wrong regulator or training record")
    brain = initialize(kind, seed)
    parameters = dict(brain.named_parameters())
    if data["weights"].keys() != parameters.keys() or info["parameters"] != sum(
        p.numel() for p in parameters.values()
    ):
        raise ValueError("Incompatible regulator")
    with torch.no_grad():
        for name, p in parameters.items():
            value = torch.tensor(data["weights"][name], dtype=p.dtype)
            if value.shape != p.shape or not value.isfinite().all():
                raise ValueError("Invalid trained parameter")
            p.copy_(value)
    return brain.to(device).eval(), info


def study(out, device, fit, *, seeds=SEEDS, kinds=KINDS, graph=False, resume=False):
    for seed in seeds:
        for kind in kinds:
            path = out / f"{kind}-{seed}.json.gz"
            expect = (kind, seed, fit)
            if resume and path.exists():
                read(path, expected=expect)
                continue
            brain, info = train(kind, seed, fit, device, graph=graph)
            write(path, brain, info)
            restored, _ = read(path, expected=expect)
            torch.testing.assert_close(
                brain.state_dict(), restored.state_dict(), atol=0, rtol=0
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/consolidation"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--batches", type=int, default=Fit.batches)
    p.add_argument("--worlds", type=int, default=Fit.worlds)
    p.add_argument("--steps", type=int, default=Fit.steps)
    args = p.parse_args()
    torch.set_num_threads(2)
    fit = Fit(steps=args.steps, worlds=args.worlds, batches=args.batches)
    study(
        args.out,
        args.device,
        fit,
        seeds=args.seeds,
        kinds=args.kinds,
        graph=args.graph,
        resume=args.resume,
    )
