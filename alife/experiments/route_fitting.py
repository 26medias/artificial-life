"""Fit, validate and reproduce actors paired with frozen local sensory models."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.experiments import routes
from alife.experiments.archive import load, save
from alife.experiments.route_trials import ROOT


@dataclass(frozen=True)
class ActorFits:
    """A study defines its network constructor, schedule and diagnostic rates."""

    out: Path
    policies: Path
    seeds: tuple[int, ...]
    offset: int
    create: Callable
    settings: Callable
    learn: Callable
    fit: object
    report: int
    rates: tuple[str, ...]
    check: Callable | None = None
    read_sensor: Callable = routes.read

    def train(
        self, seed, *, root=ROOT, fit=None, device="cpu", graph=False, verbose=False
    ):
        fit = self.fit if fit is None else fit
        cfg = self.settings(seed, root, fit)
        mixture, model = self.read_sensor(root, seed - self.offset)
        actor = self.create(seed)
        begin = monotonic()

        def report(point):
            if verbose:
                print(
                    seed,
                    point["batch"],
                    *(f"{k}={point[k]:.5f}" for k in (*self.rates, "gradient")),
                    "seconds",
                    round(monotonic() - begin, 2),
                    flush=True,
                )

        curve = self.learn(
            model,
            mixture,
            actor,
            seed,
            fit=fit,
            device=device,
            graph=graph,
            callback=report,
        )
        return {
            "settings": cfg,
            "curve": curve,
            "weights": {k: v.detach().tolist() for k, v in actor.named_parameters()},
        }

    def validate(self, data, seed, *, root=ROOT, fit=None):
        fit = self.fit if fit is None else fit
        curve = data["curve"]
        names = {"batch", "policy", "critic", "entropy", "gradient", *self.rates}
        if (
            data["settings"] != self.settings(seed, root, fit)
            or [x["batch"] for x in curve]
            != [*range(self.report, fit.batches, self.report), fit.batches]
            or any(
                row.keys() != names
                or not all(0 <= row[k] <= 1 for k in self.rates)
                or (self.check is not None and not self.check(row))
                or row["gradient"] < 0
                for row in curve
            )
            or not torch.tensor([list(row.values()) for row in curve]).isfinite().all()
        ):
            raise ValueError("Invalid actor training record")
        actor = self.create(seed)
        if data["weights"].keys() != dict(actor.named_parameters()).keys():
            raise ValueError("Unexpected actor parameters")
        with torch.no_grad():
            for key, param in actor.named_parameters():
                x = torch.as_tensor(data["weights"][key], dtype=param.dtype)
                if x.shape != param.shape or not x.isfinite().all():
                    raise ValueError("Invalid actor weights")
                param.copy_(x)
        return actor.eval()

    def read(self, seed, *, policies=None, root=ROOT, fit=None):
        policies = self.policies if policies is None else policies
        data = load(policies / f"{seed}.json.gz")
        return self.validate(data["policy"], seed, root=root, fit=fit)

    def study(
        self,
        out=None,
        *,
        seeds=None,
        root=ROOT,
        fit=None,
        device="cpu",
        graph=False,
        audit=False,
        resume=False,
        reproduce=False,
    ):
        seeds = self.seeds if seeds is None else seeds
        out = self.out if out is None else out
        if (
            not seeds
            or len(seeds) != len(set(seeds))
            or set(seeds) - set(self.seeds)
            or sum((audit, resume, reproduce)) > 1
        ):
            raise ValueError("Choose distinct fits and one archive operation")
        for seed in seeds:
            path = out / f"{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                policy = load(path)["policy"]
                self.validate(policy, seed, root=root, fit=fit)
            if reproduce or not reuse:
                fresh = self.train(
                    seed, root=root, fit=fit, device=device, graph=graph, verbose=True
                )
                self.validate(fresh, seed, root=root, fit=fit)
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

    def main(self, description):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--root", type=Path, default=ROOT)
        parser.add_argument("--out", type=Path, default=self.out)
        parser.add_argument(
            "--seeds", nargs="+", type=int, choices=self.seeds, default=self.seeds
        )
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--graph", action="store_true")
        group = parser.add_mutually_exclusive_group()
        for op in ("audit", "resume", "reproduce"):
            group.add_argument("--" + op, action="store_true")
        torch.set_num_threads(1)
        self.study(**vars(parser.parse_args()))
