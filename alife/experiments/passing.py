"""Reflect the path of a moving surface and the preceding view independently."""

from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import escape as e
from alife.experiments.archive import load, save
from alife.experiments.evaluate_escape import SCALE, Assay, Encounter, Pathway

ROOT = Path("results/escape/policies")
SELECTED = (161037, 161061)
BOOT = 165151
SPEEDS = (0.075, 0.12, 0.18)
OFFSETS = (0.08, 0.14, 0.18, 0.22, 0.245, 0.26, 0.32)
ARMS = ("intact", "mirrored", "blank", "no_binding")
MEASURES = ("hit", "turn", "radial", "rest")
RADIUS = e.TASK.radius + e.TASK.disc


@dataclass(frozen=True)
class Design:
    pairs: int = 512
    calibration: int = 165019
    test: int = 165031

    def __post_init__(self):
        if self.pairs < 2 or self.calibration == self.test:
            raise ValueError("Estimate the preferred side on a separate set of trials")


DEFAULT = Design()


@dataclass(frozen=True)
class Crossing:
    speed: float = 0.12
    offset: float = 0.0
    arm: str = "intact"

    def __post_init__(self):
        if (
            self.speed not in SPEEDS
            or self.arm not in ARMS
            or abs(self.offset) not in (0.0, *OFFSETS)
        ):
            raise ValueError("Use one of the specified passing trajectories")

    @property
    def path(self):
        return "approach" if abs(self.offset) < RADIUS else "miss"

    @property
    def distance(self):
        return RADIUS + 4 * self.speed

    @property
    def preview(self):
        return 0 if self.arm == "blank" else 3

    @property
    def intervention(self):
        return "no_binding" if self.arm == "no_binding" else "intact"

    @property
    def key(self):
        return f"{self.arm}.{self.speed:.3f}.{self.offset:+.3f}"


def conditions():
    for speed in SPEEDS:
        yield Crossing(speed)
        for offset in OFFSETS:
            for sign in (1, -1):
                for arm in ARMS if speed == 0.12 else ("intact",):
                    yield Crossing(speed, sign * offset, arm)


def left(bearing):
    return torch.stack((-bearing[..., 1], bearing[..., 0]), -1)


class Pass(Encounter):
    def path(self, prior, trial):
        fields = super().path(
            prior, Pathway(speed=trial.speed, distance=trial.distance)
        )
        sine = trial.offset / trial.distance
        inward = -math.sqrt(1 - sine * sine) * self.bearing
        tangent = sine * left(self.bearing)
        fields["surfaces.velocity"] = trial.speed * (inward + tangent)
        if trial.arm == "mirrored":
            fields["preview.velocity"] = trial.speed * (inward - tangent)
        return fields

    def frame(self, fields, offset):
        if offset < 0 and "preview.velocity" in fields:
            fields = {**fields, "surfaces.velocity": fields["preview.velocity"]}
        return super().frame(fields, offset)

    def verify(self, prior, trial, fields):
        super().verify(prior, trial, fields)
        if "preview.velocity" in fields:
            super().verify(
                prior,
                trial,
                {**fields, "surfaces.velocity": fields["preview.velocity"]},
            )

    def initial_response(self, decision):
        p = decision.signals["logits"].softmax(-1)
        headings = self.course.body.directions[1:]
        return {
            "turn": (p[..., 1:] * (left(self.bearing) @ headings.T)).sum(-1),
            "radial": (p[..., 1:] * (self.bearing @ headings.T)).sum(-1),
            "rest": p[..., 0],
        }


def encode(result):
    return {
        k: v.round().long().tolist()
        if k == "time"
        else (v * SCALE).round().long().tolist()
        for k, v in result.items()
        if k in ("time", "turn", "radial", "rest")
    }


@torch.inference_mode()
def measure(model, design=DEFAULT, device="cpu"):
    first = Pass(Assay(design.pairs, pair_seed=design.calibration), device)
    calibrate = first.histories(model, (8,))[8]
    against = encode(first.run_path(model, calibrate, Crossing()))
    probe = Pass(Assay(design.pairs, pair_seed=design.test), device)
    prior = probe.histories(model, (8,))[8]
    images = {}
    rows = {}
    for trial in conditions():

        def capture(t, fields, body, obs, response, speed=trial.speed):
            if t == 0:
                image = obs["spectrum"]
                if not torch.equal(images.setdefault(speed, image), image):
                    raise ValueError("The matched decision image changed")

        rows[trial.key] = encode(probe.run_path(model, prior, trial, capture=capture))
    return {"calibration": against, "cases": rows}


def metrics(observed, design):
    if set(observed) != {"time", "turn", "radial", "rest"}:
        raise ValueError("Incomplete first movement or contact record")
    out = {}
    for k, data in observed.items():
        v = torch.tensor(data)
        low, high = (
            (1, Encounter.horizon + 1)
            if k == "time"
            else (0 if k == "rest" else -SCALE, SCALE)
        )
        if (
            v.dtype != torch.long
            or v.shape != (2, design.pairs)
            or v.min() < low
            or v.max() > high
        ):
            raise ValueError(f"Invalid {k} measurement")
        if k == "time":
            k = "hit"
            v = (v <= Encounter.horizon).double()
        else:
            v = v.double() / SCALE
        for name, value in zip(("gain", "injury"), v.mean(-1).tolist(), strict=True):
            out[name + "." + k] = value
    return out


def score(raw, design=DEFAULT):
    calibration = metrics(raw["calibration"], design)
    orientation = calibration["injury.turn"]
    sign = 1 if orientation >= 0 else -1
    if set(raw["cases"]) != {k.key for k in conditions()}:
        raise ValueError("Incomplete passing paths")
    cases = {trial: metrics(raw["cases"][trial.key], design) for trial in conditions()}
    curves = {}
    for arm in ARMS:
        for speed in SPEEDS if arm == "intact" else (0.12,):
            name = f"{arm}.{speed:.3f}."
            for offset in OFFSETS:
                plus = cases[Crossing(speed, sign * offset, arm)]
                minus = cases[Crossing(speed, -sign * offset, arm)]
                for outcome in ("gain", "injury"):
                    for measure in MEASURES:
                        key = outcome + "." + measure
                        k = name + key
                        a, b = plus[key], minus[key]
                        # Positive turn here means the calibrated side. Retain
                        # the physical sign in the direct approach measurements.
                        if measure == "turn":
                            a, b = sign * a, sign * b
                        for label, value in (
                            ("same", a),
                            ("opposite", b),
                            ("mean", (a + b) / 2),
                            ("difference", a - b),
                        ):
                            curves.setdefault(k + "." + label, []).append(value)
    for arm in ARMS[1:]:
        for key in tuple(curves):
            if key.startswith("intact.0.120."):
                control = key.replace("intact.", arm + ".", 1)
                curves["intact_minus_" + control] = [
                    a - b for a, b in zip(curves[key], curves[control], strict=True)
                ]
    return {
        "calibration": orientation,
        "sign": sign,
        "direct": {f"{speed:.3f}": cases[Crossing(speed)] for speed in SPEEDS},
        "curves": curves,
    }


def summarize(rows, *, repeats=32768):
    targets = {}
    by_mode = {}
    for mode in e.MODES:
        entries = [row[mode] for row in rows]
        values = {
            k: torch.tensor([r["curves"][k] for r in entries], dtype=torch.float64)
            for k in entries[0]["curves"]
        }
        by_mode[mode] = {k: v.mean(0).tolist() for k, v in values.items()}
        for speed in SPEEDS:
            prefix = f"intact.{speed:.3f}."
            for key in (
                "injury.hit.mean",
                "injury.hit.difference",
                "injury.hit.same",
                "injury.hit.opposite",
                "injury.turn.mean",
                "injury.turn.difference",
                "gain.hit.mean",
            ):
                targets[mode + "." + prefix + key] = values[prefix + key]
            targets[f"{mode}.direct.{speed:.3f}"] = torch.tensor(
                [[r["direct"][f"{speed:.3f}"]["injury.hit"]] for r in entries],
                dtype=torch.float64,
            )
        for arm in ARMS[1:]:
            for measure in ("hit", "turn"):
                for key in ("mean", "difference"):
                    metric = f"intact_minus_{arm}.0.120.injury.{measure}.{key}"
                    targets[mode + "." + metric] = values[metric]
    return {
        "means": by_mode,
        "intervals": paired_curves(targets, seed=BOOT, repeats=repeats),
    }


def settings(root, mode, seed, design):
    path = root / f"{mode}-{seed}.json.gz"
    return {
        "mode": mode,
        "seed": seed,
        "design": asdict(design),
        "radius": RADIUS,
        "conditions": [asdict(v) for v in conditions()],
        "actor": hashlib.sha256(path.read_bytes()).hexdigest(),
        "eye": load(path)["eye"],
        "scale": SCALE,
        "horizon": Encounter.horizon,
    }


def study(
    out,
    device="cpu",
    *,
    root=ROOT,
    seeds=e.SEEDS,
    modes=e.MODES,
    design=DEFAULT,
    resume=False,
    audit=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not modes
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Use distinct actor seeds and eyes")
    rows = []
    for seed in seeds:
        fit = {}
        for mode in modes:
            start = monotonic()
            path = out / f"{mode}-{seed}.json.gz"
            expected = settings(root, mode, seed, design)
            reuse = audit or (resume and path.exists())
            model = e.read(root, mode, seed, device="cpu" if reuse else device)
            if reuse:
                record = load(path)
                if record["settings"] != expected:
                    raise ValueError("Controller, eye or passing trajectory changed")
            else:
                record = {
                    "settings": expected,
                    "observed": measure(model, design, device),
                    "torch": str(torch.__version__),
                    "device": str(device),
                }
            detail = score(record["observed"], design)
            if not reuse:
                save(path, record)
            fit[mode] = detail
            print(
                seed,
                mode,
                "turn",
                round(detail["calibration"], 3),
                "side rates",
                *[
                    round(
                        detail["curves"]["intact.0.120.injury.hit." + side][
                            OFFSETS.index(0.245)
                        ],
                        4,
                    )
                    for side in ("same", "opposite")
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        rows.append(fit)
    if tuple(seeds) == e.SEEDS and tuple(modes) == e.MODES and design == DEFAULT:
        other = [
            row for row, seed in zip(rows, seeds, strict=True) if seed not in SELECTED
        ]
        reduced = [
            {
                mode: {k: v for k, v in d.items() if k != "curves"}
                for mode, d in row.items()
            }
            for row in rows
        ]
        report = {
            "seeds": list(seeds),
            "selected": list(SELECTED),
            "offsets": list(OFFSETS),
            "direct": reduced,
            "all": summarize(rows),
            "other": summarize(other),
        }
        path = out / "summary.json"
        if audit:
            if report != load(path):
                raise ValueError("Summary differs from the individual reactions")
        else:
            save(path, report)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/passing"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", choices=e.SEEDS, default=e.SEEDS)
    p.add_argument("--modes", nargs="+", choices=e.MODES, default=e.MODES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
