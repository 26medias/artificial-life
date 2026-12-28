"""Calibrate simple retention rules and replay paired memories across changes."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import revision as r
from alife.experiments.archive import load, save

GRID = (0.0, 0.25, 0.50, 0.625, 0.75, 0.875, 1.0)
CHOICES = {
    "constant": tuple(product(GRID, GRID)),
    "surprise": tuple(product((0.1, 0.2, 0.3, 0.4), (0.0, 0.5, 1.0))),
}
CONTROLS = ("full", *CHOICES)
REPLAY = {"records": (True, False), "scores": (False, True), "both": (True, True)}
BOOT = 155151
TRAINING = r.Fit()


@dataclass(frozen=True)
class Assay:
    calibration: int = 1024
    lives: int = 2048
    boundary: int = 12
    calibrate_seed: int = 155101
    test_seed: int = 155137

    def __post_init__(self):
        if (
            min(self.calibration, self.lives) < 1
            or self.boundary < 2
            or self.calibrate_seed == self.test_seed
        ):
            raise ValueError("Separate calibration and test lives are required")


@dataclass(frozen=True)
class Rule:
    """A programmed retention applied only after the effect is known."""

    kind: str
    first: float = 1.0
    second: float = 1.0

    def __post_init__(self):
        if self.kind not in CONTROLS or not (
            0 <= self.first <= 1 and 0 <= self.second <= 1
        ):
            raise ValueError("Invalid retention rule")

    def __call__(self, proposed, predicted, value):
        if self.kind == "full":
            return torch.ones_like(proposed)
        if self.kind == "constant":
            return torch.stack(
                (
                    torch.full_like(proposed[..., 0], self.first),
                    torch.full_like(proposed[..., 1], self.second),
                ),
                -1,
            )
        probability = (predicted * value).sum(-1)
        unusual = probability < self.first
        return torch.stack(
            (
                (~unusual).to(proposed),
                torch.where(unusual, self.second, 1.0).to(proposed),
            ),
            -1,
        )

    def intervene(self, index, proposed, predicted, value):
        return self(proposed, predicted, value)


def streams(assay, *, calibration=False):
    seed = assay.calibrate_seed if calibration else assay.test_seed
    lives = assay.calibration if calibration else assay.lives
    return {
        (law, change): r.experience(
            seed,
            0,
            lives,
            law=law,
            change=change,
            steps=assay.boundary * 2,
            when=assay.boundary,
        )
        for law, change in product(r.LAWS, r.CHANGES)
    }


@torch.inference_mode()
def calibrate(model, assay):
    """Choose once across all six conditions. No test outcomes enter."""
    conditions = streams(assay, calibration=True)
    sample = r.Contacts(
        *(
            torch.cat([getattr(x, k) for x in conditions.values()])
            for k in ("cues", "touch", "outcomes")
        )
    )
    scores = {}
    for kind, options in CHOICES.items():
        values = []
        for pair in options:
            control = Rule(kind, *pair)
            pred = r.rollout(model, sample, override=control.intervene)
            loss = -pred["assigned"][:, assay.boundary :].double().log().mean()
            values.append(loss.item())
        chosen = options[values.index(min(values))]
        scores[kind] = {
            "candidates": [list(pair) for pair in options],
            "loss": values,
            "selected": list(chosen),
        }
    return scores


def replay(path, mode):
    if mode not in REPLAY or path.ndim != 3 or path.shape[-1] != 2:
        raise ValueError("Need one paired retention path per life")
    mask = torch.tensor(REPLAY[mode], device=path.device)

    def intervene(index, proposed, predicted, value):
        return torch.where(mask, path[:, index : index + 1], proposed)

    return intervene


def curves(output, boundary):
    p = output["assigned"].double()
    loss = -p.log()
    rates = output["retention"].double().mean(0)
    return {
        "mean": loss[:, boundary:].mean().item(),
        "loss": loss.mean(0).tolist(),
        "assigned": p.mean(0).tolist(),
        "records": rates[:, 0].tolist(),
        "scores": rates[:, 1].tolist(),
        "pool": output["pool"].double().mean(0).tolist(),
        "weights": output["weights"].double().mean(0).tolist(),
    }


@torch.inference_mode()
def measure(models, assay, settings):
    leaky = models["leaky"]
    rules = {
        "full": Rule("full"),
        **{k: Rule(k, *settings[k]["selected"]) for k in CHOICES},
    }
    table = {}
    stable = {}
    for (law, change), stream in streams(assay).items():
        arms = {k: (m, None) for k, m in models.items()}
        arms.update({k: (leaky, v.intervene) for k, v in rules.items()})
        if change != "stable":
            arms.update({k: (leaky, replay(stable[law], k)) for k in REPLAY})
        results = {}
        for arm, (model, intervention) in arms.items():
            output = r.rollout(model, stream, override=intervention, details=True)
            if arm == "leaky":
                if change == "stable":
                    stable[law] = output["retention"]
                elif not torch.equal(
                    output["retention"][:, : assay.boundary],
                    stable[law][:, : assay.boundary],
                ):
                    raise ValueError("A change leaked into the first half of life")
            results[arm] = curves(output, assay.boundary)
        table[f"{law}.{change}"] = results
    return table


def settings(root, seed, assay, fit):
    return {
        "seed": seed,
        "fit": asdict(fit),
        "assay": asdict(assay),
        "digests": {
            k: hashlib.sha256((root / f"{k}-{seed}.json.gz").read_bytes()).hexdigest()
            for k in r.MODES
        },
    }


def record(root, seed, assay, fit, sources):
    models = {
        mode: r.read(root, seed, mode, sources=sources, fit=fit) for mode in r.MODES
    }
    controls = calibrate(models["leaky"], assay)
    return {
        **settings(root, seed, assay, fit),
        "calibration": controls,
        "measurements": measure(models, assay, controls),
    }


def aggregate(record):
    values = {}
    order = [f"{law}.{change}" for law, change in product(r.LAWS, r.CHANGES)]
    measurements = record["measurements"]
    for arm in (*r.MODES, *CONTROLS, *REPLAY):
        keys = [k for k in order if not (arm in REPLAY and k.endswith(".stable"))]
        row = [measurements[k][arm]["mean"] for k in keys]
        values[arm] = [sum(row) / len(row), *row]
        if arm != "leaky":
            baseline = [measurements[k]["leaky"]["mean"] for k in keys]
            diffs = [a - b for a, b in zip(row, baseline, strict=True)]
            values[arm + "-leaky"] = [sum(diffs) / len(diffs), *diffs]
    return values


def summarize(rows, assay, fit):
    indices = [row["seed"] for row in rows]
    estimates = [aggregate(row) for row in rows]
    values = {k: [run[k] for run in estimates] for k in estimates[0]}
    labels = [f"{law}.{change}" for law, change in product(r.LAWS, r.CHANGES)]
    return {
        "seeds": indices,
        "fit": asdict(fit),
        "assay": asdict(assay),
        "columns": ["mean", *labels],
        "replay_columns": [
            "changed",
            *(k for k in labels if not k.endswith(".stable")),
        ],
        "fits": values,
        "statistics": paired_curves(values, seed=BOOT, repeats=32768),
    }


def study(
    root,
    out,
    *,
    seeds=r.SEEDS,
    sources=r.SOURCES,
    assay=Assay(),
    fit=TRAINING,
    resume=False,
    audit=False,
):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Specify one or more independent fits")
    records = []
    for seed in seeds:
        path = out / f"{seed}.json.gz"
        clock = monotonic()
        if resume and not audit and path.exists():
            data = load(path)
            if any(data[k] != v for k, v in settings(root, seed, assay, fit).items()):
                raise ValueError(
                    "Different models or encounters in existing evaluation"
                )
        else:
            data = record(root, seed, assay, fit, sources)
            if audit:
                if data != load(path):
                    raise ValueError(
                        "Paired forecasts differ from the original evaluation"
                    )
            else:
                save(path, data)
        records.append(data)
        means = aggregate(data)
        print(
            seed,
            *(f"{k} {means[k][0]:.5f}" for k in (*r.MODES, *CONTROLS)),
            "seconds",
            round(monotonic() - clock, 1),
            flush=True,
        )
    summary = summarize(records, assay, fit)
    if tuple(seeds) == r.SEEDS:
        path = out / "summary.json"
        if audit:
            if summary != load(path):
                raise ValueError("Inconsistent summary across fits")
        else:
            save(path, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/revision"))
    p.add_argument("--sources", type=Path, default=r.SOURCES)
    p.add_argument("--out", type=Path, default=Path("runs/revision-eval"))
    p.add_argument("--seeds", type=int, nargs="+", default=r.SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
