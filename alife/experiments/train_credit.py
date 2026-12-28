"""Fit separate or shared learning gains in populations of six private learners."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.experiments.archive import load, save
from alife.experiments.credit import DEFAULT_FIELD, KINDS, Adaptive
from alife.experiments.credit_course import Course, Trainer
from alife.experiments.exchange_learning import DEFAULT_RATES
from alife.learning.optimization import fit_batches

FORMAT = "private-gain-1"
SEEDS = (131101, 131113, 131127, 131139, 131153, 131165, 131179, 131191)


@dataclass(frozen=True)
class Fit:
    worlds: int = 192
    steps: int = 128
    batches: int = 480
    lr: float = 0.012
    max_norm: float = 1.0
    reconstruct: float = 0.025
    truncate: int = 0
    first_order: bool = False
    stochastic: bool = True
    budgeted: bool = True

    def __post_init__(self):
        if (
            any(
                type(v) is not int
                for v in (self.worlds, self.steps, self.batches, self.truncate)
            )
            or min(self.worlds, self.batches) < 1
            or self.steps < 4
            or self.batches > 1_000_000
            or not 0 <= self.truncate <= self.steps
            or any(
                type(v) is not bool
                for v in (self.first_order, self.stochastic, self.budgeted)
            )
            or self.first_order
            and self.stochastic
            or min(self.lr, self.max_norm) <= 0
            or self.reconstruct < 0
            or not all(
                math.isfinite(x) for x in (self.lr, self.max_norm, self.reconstruct)
            )
        ):
            raise ValueError("Invalid training settings")


def initialize(kind, seed, fit=Fit()):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Adaptive(kind, stochastic=fit.stochastic, budgeted=fit.budgeted)


def train(kind, seed, fit, device, *, graph=False, every=20):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("CUDA capture requires a GPU")
    brain = initialize(kind, seed, fit).to(device)
    course = Course(brain, device)
    trainer = Trainer(brain, fit, course, graph=graph)
    start = monotonic()

    def report(row):
        print(
            kind,
            seed,
            row["batch"],
            *(
                round(row[k], 6)
                for k in (
                    "net",
                    "late",
                    "motor",
                    "pump",
                    "spread",
                    "reconstruction",
                    "gradient",
                )
            ),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )

    curve = fit_batches(
        trainer,
        lambda i: course.batch(fit.worlds, fit.steps, seed, i),
        every=every,
        callback=report,
    )
    info = {
        "kind": kind,
        "seed": seed,
        "fit": asdict(fit),
        "device": str(device),
        "graph": graph,
        "torch": str(torch.__version__),
        "body": asdict(DEFAULT_FIELD),
        "rates": asdict(DEFAULT_RATES),
        "slots": course.slots,
        "curve": curve,
        "parameters": sum(p.numel() for p in brain.parameters()),
    }
    return brain.cpu().eval(), info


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
    packet = load(path)
    report = packet["report"]
    kind, seed, fit = report["kind"], report["seed"], Fit(**report["fit"])
    curve = report["curve"]
    batches = [p["batch"] for p in curve]
    if (
        packet["format"] != FORMAT
        or kind not in KINDS
        or report["body"] != asdict(DEFAULT_FIELD)
        or report["rates"] != asdict(DEFAULT_RATES)
        or report["slots"] != 6
        or (expected is not None and (kind, seed, fit) != expected)
        or not batches
        or batches != sorted(set(batches))
        or batches[0] <= 0
        or batches[-1] != fit.batches
        or not all(math.isfinite(v) for point in curve for v in point.values())
    ):
        raise ValueError("Incompatible gain training record")
    brain = initialize(kind, seed, fit)
    params = dict(brain.named_parameters())
    if (
        params.keys() != packet["weights"].keys()
        or sum(x.numel() for x in params.values()) != report["parameters"]
    ):
        raise ValueError("Incompatible gain parameters")
    with torch.no_grad():
        for name, param in params.items():
            value = torch.tensor(packet["weights"][name], dtype=param.dtype)
            if value.shape != param.shape or not value.isfinite().all():
                raise ValueError("Invalid fitted parameter")
            param.copy_(value)
    return brain.to(device).eval(), report


def study(
    out, device, *, fit=Fit(), seeds=SEEDS, kinds=None, resume=False, graph=False
):
    if kinds is None:
        kinds = ("leaky", "direct") if fit.budgeted else KINDS
    for seed in seeds:
        for kind in kinds:
            path = out / f"{kind}-{seed}.json.gz"
            settings = (kind, seed, fit)
            if resume and path.exists():
                read(path, expected=settings)
                continue
            brain, report = train(*settings, device, graph=graph)
            write(path, brain, report)
            loaded, _ = read(path, expected=settings)
            torch.testing.assert_close(
                loaded.state_dict(), brain.state_dict(), atol=0, rtol=0
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/credit/policies"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--kinds", nargs="+", choices=KINDS)
    p.add_argument("--worlds", type=int, default=Fit.worlds)
    p.add_argument("--steps", type=int, default=Fit.steps)
    p.add_argument("--batches", type=int, default=Fit.batches)
    p.add_argument("--truncate", type=int, default=Fit.truncate)
    p.add_argument(
        "--first-order", action=argparse.BooleanOptionalAction, default=Fit.first_order
    )
    p.add_argument(
        "--stochastic", action=argparse.BooleanOptionalAction, default=Fit.stochastic
    )
    p.add_argument(
        "--budgeted", action=argparse.BooleanOptionalAction, default=Fit.budgeted
    )
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    fit = Fit(
        worlds=args.worlds,
        steps=args.steps,
        batches=args.batches,
        truncate=args.truncate,
        first_order=args.first_order,
        stochastic=args.stochastic,
        budgeted=args.budgeted,
    )
    study(
        args.out,
        args.device,
        fit=fit,
        seeds=args.seeds,
        kinds=args.kinds,
        resume=args.resume,
        graph=args.graph,
    )
