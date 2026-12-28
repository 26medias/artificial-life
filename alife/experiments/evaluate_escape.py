"""Evaluate acquired avoidance, early effort and free behavior with a trained optical history."""

from __future__ import annotations

import argparse
import hashlib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Layout
from alife.experiments import escape as e
from alife.experiments.approach import Probe, Return
from alife.experiments.archive import load, save
from alife.experiments.evaluate_navigation import free, ledger_metrics
from alife.habitats.retina import SpectralEye
from alife.learning.encounters import Course, batch
from alife.spatial import entry_time

BOOT = 161151
SCALE = 100000
CONTROLS = ("no_motion", "no_head", "no_binding", "no_regulation")
OBSERVATIONS = (
    "radial",
    "transverse",
    "away",
    "toward",
    "rest",
    *(f"{group}{i}" for group in ("level", "drive") for i in range(4)),
)
BASELINES = ("rest", "random")


@dataclass(frozen=True)
class Assay:
    pairs: int = 1024
    lives: int = 2048
    pair_seed: int = 161101
    free_seed: int = 161137

    def __post_init__(self):
        if min(self.pairs, self.lives) < 2:
            raise ValueError("Supply at least two independent pairs and lives")


@dataclass(frozen=True)
class Pathway:
    path: str = "approach"
    speed: float = 0.12
    distance: float = 0.68
    preview: int = 3
    novel: bool = False
    exposed: bool = True
    intervention: str = "intact"

    def __post_init__(self):
        if (
            self.path not in ("approach", "retreat", "miss")
            or self.intervention not in ("intact", *CONTROLS)
            or not 0 < self.speed <= 0.2
            or not 0.245 < self.distance < 2.2
            or self.preview not in (0, 3)
        ):
            raise ValueError("Unsupported path, history or intervention")


CASES = {
    "approach": Pathway(),
    "retreat": Pathway("retreat"),
    "miss": Pathway("miss"),
    "novel": Pathway(novel=True),
    "naive": Pathway(exposed=False),
    "sudden": Pathway(preview=0),
    "urgent": Pathway(speed=0.18, distance=0.75, preview=0),
    "slow": Pathway(speed=0.075, distance=0.50),
    "fast": Pathway(speed=0.18, distance=0.92),
    **{
        f"{arm}.{motion}": Pathway(path=motion, intervention=arm)
        for arm in CONTROLS
        for motion in ("approach", "retreat")
    },
}


@contextmanager
def intervene(model, arm):
    head = model.read_forecast
    if arm == "no_head":
        model.read_forecast = False
    try:
        yield "intact" if arm == "no_head" else arm
    finally:
        model.read_forecast = head


class Encounter(Probe):
    """Delay action while a surface follows one of three matched trajectories."""

    def __init__(self, assay, device, task=e.TASK):
        super().__init__(assay.pairs, device, seed=assay.pair_seed, rays=task.rays)
        self.cfg = replace(self.cfg, reach=task.reach, cost=task.cost, side=task.side)
        self.course = Course(self.cfg, device, sensor=SpectralEye)

    def path(self, prior, trial):
        fields = self.returning(
            prior, Return(speed=trial.speed, distance=trial.distance, novel=trial.novel)
        )
        if trial.path == "retreat":
            fields["surfaces.velocity"] = -fields["surfaces.velocity"]
        if trial.path == "miss":
            lateral = torch.stack((-self.bearing[..., 1], self.bearing[..., 0]), -1)
            sine = (self.cfg.radius + self.cfg.disc + 0.045) / trial.distance
            fields["surfaces.velocity"] = trial.speed * (
                -self.bearing * (1 - sine * sine) ** 0.5 + lateral * sine
            )
        return fields

    def verify(self, prior, trial, fields):
        delta = fields["surfaces.position"] - prior.body["position"]
        radius = fields["surfaces.radius"] + prior.body["radius"]
        v = fields["surfaces.velocity"]
        future = entry_time(self.cfg.box, delta, self.horizon * v, radius)
        previous = entry_time(self.cfg.box, delta, -trial.preview * v, radius)
        if (
            not (future.isfinite() == (trial.path == "approach")).all()
            or previous.isfinite().any()
        ):
            raise ValueError(
                "A resting body would not have the intended contact sequence"
            )

    def frame(self, fields, offset):
        """Place the surface analytically to share an exact decision image."""
        pos = fields["surfaces.position"]
        return {
            **fields,
            "surfaces.position": self.cfg.box.move(
                pos, fields["surfaces.velocity"], offset
            )[0],
        }

    @torch.no_grad()
    def run_path(self, model, prior, trial, *, capture=None):
        fields = self.path(prior, trial)
        self.verify(prior, trial, fields)
        body, memory = prior.body, prior.memory
        if trial.intervention == "no_regulation":
            memory = {
                **memory,
                **{k: torch.zeros_like(memory[k]) for k in ("pool", "drive")},
            }
        rest = self.data.layout.zeros(dtype=torch.long)
        time = self.data.layout.full(self.horizon + 1)
        effort = torch.zeros_like(time)
        responses = {}
        clock = prior.tick + 3
        with intervene(model, trial.intervention) as arm:
            for t in range(-3, self.horizon):
                scene = self.frame(fields, t) if t < 0 else fields
                if t < -trial.preview:
                    # Matched blank frames preserve age and secretion phase.
                    scene["surfaces.active"] = torch.zeros_like(
                        scene["surfaces.active"]
                    )
                obs = self.course.eye.observe(scene, body)
                choice = model.step(
                    obs,
                    memory,
                    {},
                    forced=rest if t < 0 else None,
                    draw=None if t < 0 else self.draws[t],
                    intervention=arm,
                )
                if capture is not None:
                    capture(t, scene, body, obs, choice)
                if t == 0:
                    responses.update(self.initial_response(choice))
                later, body, events = self.course.advance(
                    scene, body, choice.actions, clock + t
                )
                memory = choice.memory
                if t < 0:
                    continue
                fields = later
                if t < 4:
                    effort += events["effort"]
                time = torch.where(events["touch"].sum(-1) > 0, t + 1, time)
        responses["time"] = time
        responses["moves"] = effort
        return {k: v.reshape(2, self.worlds) for k, v in responses.items()}


@torch.no_grad()
def pairs(model, assay, device):
    probe = Encounter(assay, device)
    histories = {v: probe.histories(model, (8,), exposed=v)[8] for v in (False, True)}
    if (
        not histories[True].memory["occupied"].sum(-1).eq(1).all()
        or histories[False].memory["occupied"].any()
    ):
        raise ValueError("Unexpected private contact count")
    common = []

    def observe(t, fields, body, obs, decision):
        if t == 0:
            common.append(obs["spectrum"])

    result = {}
    for label, trial in CASES.items():
        output = probe.run_path(
            model,
            histories[trial.exposed],
            trial,
            capture=observe if label in ("approach", "retreat", "miss") else None,
        )
        result[label] = {
            k: (v * SCALE if k in OBSERVATIONS else v).round().long().tolist()
            for k, v in output.items()
        }
    if len(common) != 3 or not all(torch.equal(one, common[0]) for one in common):
        raise ValueError("Trajectory comparison changed the final panorama")
    return result


def habitats():
    task = e.TASK
    return {
        "ordinary": task,
        "drift": replace(task, aim=False),
        "crowded": replace(task, surfaces=task.surfaces * 2),
        "inertia": replace(task, inertia=0.65),
    }


@torch.no_grad()
def lives(model, assay, device):
    results = {}
    for kind, cfg in habitats().items():
        inp, draw = batch(
            cfg, Layout(assay.lives, 1, torch.device("cpu")), assay.free_seed, 0
        )
        inp, draw = inp.to(device), draw.to(device)
        course = Course(cfg, device, sensor=SpectralEye)
        arms = ("intact", *CONTROLS, *BASELINES) if kind == "ordinary" else ("intact",)
        for arm in arms:
            with intervene(model, arm) as setting:
                _, ledger = free(model, course, inp, draw, arm=setting)
            results[kind if arm == "intact" else arm] = ledger.tolist()
    return results


def branch_metrics(values, label, assay):
    if set(values) != {"time", "moves", *OBSERVATIONS}:
        raise ValueError("Missing or undeclared response")
    stats = {}
    for name, data in values.items():
        x = torch.tensor(data)
        lo, hi = {
            "time": (1, Encounter.horizon + 1),
            "moves": (0, 4),
            "radial": (-SCALE, SCALE),
        }.get(name, (0, SCALE))
        if (
            x.dtype != torch.long
            or x.shape != (2, assay.pairs)
            or x.min() < lo
            or x.max() > hi
        ):
            raise ValueError(f"Invalid {name} in {label}")
        if label == "naive" and name != "moves" and not torch.equal(x[0], x[1]):
            raise ValueError("Unobserved consequences changed precontact behavior")
        if (
            label.startswith("no_regulation.")
            and name.startswith(("level", "drive"))
            and x.any()
        ):
            raise ValueError("Suppressed physiology was active")
        if name == "time":
            x = (x <= Encounter.horizon).double()
            name = "contact"
        elif name in OBSERVATIONS:
            x = x.double() / SCALE
        after_gain, after_harm = x.double().mean(-1).tolist()
        stats[name] = {
            "gain": after_gain,
            "harm": after_harm,
            "gap": after_gain - after_harm,
        }
    stats["active"] = {k: float(k != "gap") - v for k, v in stats["rest"].items()}
    return stats


def score(raw, mode, assay):
    paired, free_lives = raw["pairs"], raw["lives"]
    worlds = habitats()
    if set(paired) != set(CASES) or set(free_lives) != {*worlds, *CONTROLS, *BASELINES}:
        raise ValueError("Incomplete test conditions")
    if mode == "snapshot":
        for motion in ("approach", "retreat"):
            if paired[motion] != paired[f"no_motion.{motion}"]:
                raise ValueError("Repeating the present changed a snapshot eye")
        if free_lives["ordinary"] != free_lives["no_motion"]:
            raise ValueError("Snapshot ablation changed the life history")
    encounters = {k: branch_metrics(v, k, assay) for k, v in paired.items()}
    trials = {}
    for label, ledger in free_lives.items():
        x = torch.tensor(ledger)
        cfg = worlds.get(label, e.TASK)
        if (
            x.shape != (assay.lives, 3)
            or x.dtype != torch.long
            or x.min() < 0
            or x[:, 2].max() > cfg.steps
            or x[:, :2].sum(-1).max() > cfg.surfaces - 1 + cfg.releases
            or (label == "rest" and x[:, 2].any())
        ):
            raise ValueError(f"Invalid lifetime encounters or movements in {label}")
        trials[label] = ledger_metrics(x, cfg)
    return {"pairs": encounters, "lives": trials}


def flatten(result):
    pairs, worlds = result["pairs"], result["lives"]
    row = {
        f"{condition}.{measure}.{branch}": value
        for condition, test in pairs.items()
        for measure, metrics in test.items()
        for branch, value in metrics.items()
    }
    row.update(
        {
            f"free.{world}.{k}": value
            for world, data in worlds.items()
            for k, value in data.items()
            if k != "se"
        }
    )
    row["specificity"] = row["approach.contact.gap"] - row["novel.contact.gap"]
    for prefix in ("", *(k + "." for k in CONTROLS)):
        for name in (
            "active",
            "moves",
            "radial",
            "transverse",
            *(k for k in OBSERVATIONS if k.startswith(("level", "drive"))),
        ):
            suffix = f".{name}.harm"
            row[prefix + "motion." + name] = (
                row[prefix + "approach" + suffix] - row[prefix + "retreat" + suffix]
            )
    for arm in CONTROLS:
        for metric in (
            "approach.contact.gap",
            "approach.contact.harm",
            "motion.active",
        ):
            row[f"intact_minus.{arm}.{metric}"] = row[metric] - row[f"{arm}.{metric}"]
        row[f"intact_minus.{arm}.net"] = (
            row["free.ordinary.net"] - row[f"free.{arm}.net"]
        )
    row["preview_avoided"] = row["sudden.contact.harm"] - row["approach.contact.harm"]
    return row


def summarize(rows, *, repeats=32768):
    values = {
        mode: {
            k: torch.tensor([r[mode][k] for r in rows], dtype=torch.float64)
            for k in rows[0][mode]
        }
        for mode in e.MODES
    }
    means = {
        mode: {k: x.mean().item() for k, x in data.items()}
        for mode, data in values.items()
    }
    # Report levels and matched differences. The observational unit is the fit.
    keep = (
        "specificity",
        "motion.active",
        "motion.moves",
        "motion.radial",
        "motion.transverse",
        "preview_avoided",
        "approach.contact.gain",
        "approach.contact.harm",
        "approach.contact.gap",
        "novel.contact.gap",
        "miss.contact.gap",
        "urgent.contact.harm",
        "slow.contact.harm",
        "fast.contact.harm",
        *(f"free.{k}.net" for k in habitats()),
        *(f"free.ordinary.{k}" for k in ("gain", "harm", "active", "no_harm")),
        *(k for k in means["history"] if k.startswith("intact_minus.")),
    )
    contrasts = {}
    for k in keep:
        h, s = values["history"][k], values["snapshot"][k]
        for label, x in (
            ("history", h),
            ("snapshot", s),
            ("history_minus_snapshot", h - s),
        ):
            contrasts[f"{label}.{k}"] = x[:, None]
    report = paired_curves(contrasts, seed=BOOT, repeats=repeats)
    report["estimates"] = {
        name: {key: v[0] for key, v in detail.items()}
        for name, detail in report["estimates"].items()
    }
    return {"means": means, **report}


def settings(root, seed, mode, assay):
    source = root / f"{mode}-{seed}.json.gz"
    return {
        "seed": seed,
        "mode": mode,
        "assay": asdict(assay),
        "task": asdict(e.TASK),
        "fit": asdict(e.FIT),
        "actor": hashlib.sha256(source.read_bytes()).hexdigest(),
        "eye": load(source)["eye"],
        "cases": {k: asdict(v) for k, v in CASES.items()},
        "scale": SCALE,
        "horizon": Encounter.horizon,
    }


def study(
    root,
    out,
    device="cpu",
    *,
    seeds=e.SEEDS,
    modes=e.MODES,
    assay=Assay(),
    resume=False,
    audit=False,
):
    if (
        not seeds
        or not modes
        or len(set(seeds)) != len(seeds)
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Use distinct paired seeds and eye conditions")
    fits = []
    baselines = None
    start = monotonic()
    for seed in seeds:
        row = {}
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            metadata = settings(root, seed, mode, assay)
            reuse = audit or (resume and path.exists())
            model = e.read(root, mode, seed, device="cpu" if reuse else device)
            if reuse:
                raw = load(path)
                if raw["settings"] != metadata:
                    raise ValueError("Weights or experiment settings changed")
            else:
                raw = {
                    "settings": metadata,
                    "pairs": pairs(model, assay, device),
                    "lives": lives(model, assay, device),
                    "device": str(device),
                    "torch": str(torch.__version__),
                }
            trial = flatten(score(raw, mode, assay))
            reference = {key: raw["lives"][key] for key in BASELINES}
            if baselines is None:
                baselines = reference
            elif baselines != reference:
                raise ValueError("Uncontrolled differences between reference actions")
            if not reuse:
                save(path, raw)
            row[mode] = trial
            print(
                seed,
                mode,
                "contact",
                *(round(trial[f"approach.contact.{b}"], 4) for b in ("gain", "harm")),
                "specificity",
                round(trial["specificity"], 4),
                "motion",
                round(trial["motion.active"], 4),
                "net",
                round(trial["free.ordinary.net"], 4),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        fits.append(row)
    if set(modes) != set(e.MODES):
        return fits
    report = {
        "seeds": list(seeds),
        "assay": asdict(assay),
        "fits": fits,
        "all": summarize(fits),
    }
    unseen = [r for seed, r in zip(seeds, fits, strict=True) if seed != e.SEEDS[0]]
    if 0 < len(unseen) < len(fits):
        report["excluding_first"] = summarize(unseen)
    if tuple(seeds) == e.SEEDS and assay == Assay():
        dest = out / "summary.json"
        if audit:
            if load(dest) != report:
                raise ValueError("Estimates differ from saved observations")
        else:
            save(dest, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/escape"))
    p.add_argument("--out", type=Path, default=Path("runs/escape-eval"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", choices=e.SEEDS, default=e.SEEDS)
    p.add_argument("--modes", nargs="+", choices=e.MODES, default=e.MODES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
