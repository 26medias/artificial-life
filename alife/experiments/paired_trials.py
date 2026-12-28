"""Archive matched tests and estimate uncertainty over independently trained policies."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_blocks
from alife.experiments.archive import load, save


@dataclass(frozen=True)
class PairedTrials:
    out: Path
    design: object
    boot: int
    report: tuple[str, ...]
    settings: Callable
    generate: Callable
    verify: Callable
    seeds: tuple[int, ...]
    read: Callable
    development: int = 0
    root: Path | None = None

    def inputs(self, root, seed):
        return (self.read(root, seed),)

    def trial(
        self,
        seed,
        out,
        *,
        root=None,
        design=None,
        device="cpu",
        audit=False,
        reproduce=False,
        resume=False,
        **options,
    ):
        if seed not in self.seeds or sum((audit, reproduce, resume)) > 1:
            raise ValueError("Use a registered fit and one operation")
        design = self.design if design is None else design
        root = self.root if root is None else root
        cfg = self.settings(seed, root, design)
        path = out / f"{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            saved = load(path)
            if saved["settings"] != cfg:
                raise ValueError("Changed fitted model or comparison")
            records = saved["records"]
        if not reuse or reproduce:
            candidate = self.generate(
                *self.inputs(root, seed), design, cfg, device, **options
            )
            if reproduce and candidate != records:
                raise ValueError("Predictions, readouts or movements changed")
            records = candidate
        metrics = self.verify(records, design)
        if not reuse:
            save(
                path,
                {
                    "settings": cfg,
                    "records": records,
                    "torch": str(torch.__version__),
                    "device": str(device),
                },
            )
        return metrics

    def study(self, out=None, *, seeds=None, repeats=32768, **options):
        out = self.out if out is None else out
        seeds = self.seeds if seeds is None else seeds
        if not seeds or len(seeds) != len(set(seeds)) or set(seeds) - set(self.seeds):
            raise ValueError("Use distinct registered fits")
        fits = {}
        for seed in seeds:
            start = monotonic()
            fits[seed] = self.trial(seed, out, **options)
            print(
                seed,
                *(f"{k}={fits[seed][k][-1]:.5f}" for k in self.report),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
        if set(fits) == set(self.seeds):
            path = out / "summary.json"
            metrics = paired_blocks(
                fits,
                self.seeds,
                development=self.development,
                seed=self.boot,
                repeats=repeats,
            )
            if options.get("audit") or options.get("reproduce"):
                if load(path) != metrics:
                    raise ValueError("Aggregate results changed")
            else:
                save(path, metrics)
        return fits

    def parser(self, description):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--out", type=Path, default=self.out)
        if self.root is not None:
            parser.add_argument("--root", type=Path, default=self.root)
        parser.add_argument(
            "--seeds", nargs="+", type=int, choices=self.seeds, default=self.seeds
        )
        parser.add_argument("--device", default="cpu")
        group = parser.add_mutually_exclusive_group()
        for name in ("audit", "reproduce", "resume"):
            group.add_argument("--" + name, action="store_true")
        return parser
