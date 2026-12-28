"""Run and audit matched transfer trials for fitted visual controllers."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_blocks
from alife.core import Layout
from alife.experiments import risk as r
from alife.experiments.archive import load, save

POLICIES = Path("results/risk/policies")


@dataclass(frozen=True)
class Design:
    worlds: int = 128
    batches: int = 8
    offset: int = 1000

    def __post_init__(self):
        if (
            any(type(x) is not int or x < 1 for x in (self.worlds, self.batches))
            or type(self.offset) is not int
        ):
            raise ValueError("Use a positive population and batch count")


@dataclass(frozen=True)
class VisualTrials:
    """A scene supplies the rollouts and their independent observer.

    The observer returns totals over the worlds in one batch. Persist every
    row and bind it to the exact policy, geometry and random stream.
    """

    out: Path
    design: Design
    bootstrap: int
    metrics: tuple[str, ...]
    sample: Callable
    inspect: Callable
    contrasts: Callable
    settings: Callable | None = None

    def trial(
        self,
        out,
        seed,
        mode,
        *,
        policies=POLICIES,
        root=r.ROOT,
        design=None,
        scene=r.SCENE,
        law=r.LAW,
        fit=r.FIT,
        device="cpu",
        resume=False,
        reproduce=False,
        audit=False,
    ):
        if (
            mode not in r.MODES
            or seed not in r.SEEDS
            or sum((resume, reproduce, audit)) > 1
        ):
            raise ValueError("Use a known controller and one archive operation")
        if design is None:
            design = self.design
        source = policies / f"{mode}-{seed}.json.gz"
        path = out / source.name
        cfg = {
            "mode": mode,
            "seed": seed,
            "design": asdict(design),
            "scene": asdict(scene),
            "law": asdict(law),
            "source": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        if self.settings is not None:
            cfg["transfer"] = self.settings(scene)
        policy = r.read(policies, mode, seed, root=root, cfg=scene, law=law, fit=fit)
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            saved = load(path)
            if saved["settings"] != cfg or len(saved["records"]) != design.batches:
                raise ValueError("Missing trials or changed controller, seed or scene")
        if not reuse or reproduce:
            policy.to(device)
            layout = Layout(design.worlds, 1, torch.device(device))
        rows = []
        totals = {}
        for i in range(design.batches):
            if reuse and not reproduce:
                raw = saved["records"][i]
            else:
                raw = self.sample(policy, scene, law, layout, seed + design.offset, i)
                if reproduce and raw != saved["records"][i]:
                    raise ValueError(
                        "Visual actions, contacts or measured survival changed"
                    )
            metrics = self.inspect(
                raw, mode, scene, law, design.worlds, seed + design.offset, i
            )
            for k, value in metrics.items():
                totals[k] = totals.get(k, 0) + value
            rows.append(raw)
        means = {
            k: value / (design.worlds * design.batches) for k, value in totals.items()
        }
        if reuse and saved["means"] != means:
            raise ValueError("Inconsistent reported outcomes")
        if not reuse:
            save(
                path,
                {
                    "settings": cfg,
                    "records": rows,
                    "means": means,
                    "device": str(device),
                    "torch": str(torch.__version__),
                },
            )
        return means

    def study(
        self, out=None, *, seeds=r.SEEDS, modes=r.MODES, repeats=32768, **options
    ):
        out = self.out if out is None else out
        if any(
            not used or len(set(used)) != len(used) or set(used) - set(known)
            for used, known in ((seeds, r.SEEDS), (modes, r.MODES))
        ):
            raise ValueError("Use distinct known policies")
        fits = {}
        for seed in seeds:
            group = {}
            for mode in modes:
                start = monotonic()
                row = self.trial(out, seed, mode, **options)
                group[mode] = row
                print(
                    seed,
                    mode,
                    *(f"{k}={row[k]:.5f}" for k in self.metrics),
                    "seconds",
                    round(monotonic() - start, 2),
                    flush=True,
                )
            if set(modes) == set(r.MODES):
                fits[seed] = self.contrasts(group)
        if set(fits) == set(r.SEEDS):
            summary = paired_blocks(
                fits, r.SEEDS, development=1, seed=self.bootstrap, repeats=repeats
            )
            path = out / "summary.json"
            if options.get("audit") or options.get("reproduce"):
                if load(path) != summary:
                    raise ValueError("Estimated effects changed")
            else:
                save(path, summary)
        return fits

    def parser(self, description):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--out", type=Path, default=self.out)
        parser.add_argument("--policies", type=Path, default=POLICIES)
        parser.add_argument("--root", type=Path, default=r.ROOT)
        parser.add_argument("--modes", nargs="+", choices=r.MODES, default=r.MODES)
        parser.add_argument(
            "--seeds", nargs="+", type=int, choices=r.SEEDS, default=r.SEEDS
        )
        parser.add_argument("--device", default="cpu")
        group = parser.add_mutually_exclusive_group()
        for flag in ("audit", "resume", "reproduce"):
            group.add_argument("--" + flag, action="store_true")
        return parser
