"""Measure transfer across a change of sense with intact or reflected memory keys."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Layout, RandomStream
from alife.experiments import nocturnal as n
from alife.experiments.archive import load, save
from alife.habitats.encounters import Passage
from alife.habitats.trails import Trails
from alife.habitats.vapor import CHEMISTRY, Exposure
from alife.learning.encounters import batch
from alife.learning.vapor import TrailCourse
from alife.neural.recall import RecallNavigator

BOOT = 167151
PAIRED = ("intact", "reflected")
SINGLE = (*PAIRED, "no_recall")
BLOCKS = 8
METRICS = ("gain", "harm", "effort", "net")


@dataclass(frozen=True)
class Design:
    worlds: int = 2048
    seed: int = 167031

    def __post_init__(self):
        if self.worlds < 1:
            raise ValueError("Use a nonempty population")


@dataclass(frozen=True)
class Test:
    task: Passage
    exposure: Exposure
    arms: tuple[str, ...] = PAIRED
    chemistry: Trails = CHEMISTRY

    @property
    def prefix(self):
        return self.exposure.switch or self.task.steps


def conditions(task=n.TASK):
    if task.steps != BLOCKS * task.period:
        raise ValueError("Use eight complete release periods")
    dusk = Exposure("light", task.steps // 2)
    dawn = Exposure("odor", task.steps // 2)
    return {
        "light": Test(task, Exposure(), SINGLE),
        "odor": Test(task, Exposure("odor"), SINGLE),
        "dusk": Test(task, dusk, (*SINGLE, "clear")),
        "dawn": Test(task, dawn, SINGLE),
        "reversal": Test(replace(task, reverse=True), dusk),
        "crowded": Test(replace(task, surfaces=2 * task.surfaces), dusk),
        "drift": Test(replace(task, aim=False), dusk),
        "brief": Test(task, dusk, chemistry=replace(CHEMISTRY, releases=1)),
        "small": Test(
            replace(task, radius=0.05, rays=32),
            dusk,
            chemistry=replace(CHEMISTRY, sites=3),
        ),
    }


def adapt(model, test):
    """Keep learned parameters and replace only the receptor geometry."""
    spec = replace(model.spec, rays=test.task.rays, sites=test.chemistry.sites)
    if spec == model.spec:
        return model
    with torch.random.fork_rng(devices=[]):
        other = RecallNavigator(model.codec, spec).to(model.motors.device)
    other.load_state_dict(model.state_dict(), strict=True)
    return other.eval()


def coordinates(seed, worlds, width, device):
    u = RandomStream(seed, "cpu", "odor axes").uniform(worlds, 1, width)
    return (2 * (u > 0.5).float() - 1).to(device)


def action_hash(actions):
    return hashlib.sha256(
        actions.cpu().to(torch.uint8).contiguous().numpy().tobytes()
    ).hexdigest()


def record(run, test):
    """Store individual counts for each release period plus action history checks."""
    values = torch.cat((run.contacts, run.effort[..., None]), -1)
    ledger = (
        values[:, :, 0].unflatten(0, (BLOCKS, test.task.period)).sum(1).transpose(0, 1)
    )
    net = run.contacts[..., 0] - run.contacts[..., 1] - test.task.cost * run.effort
    if not torch.equal(net, run.rewards) or not torch.equal(
        run.effort.bool(), run.actions != 0
    ):
        raise ValueError("Inconsistent movement or intake cost")
    return {
        "blocks": ledger.long().tolist(),
        "prefix": action_hash(run.actions[: test.prefix]),
        "complete": action_hash(run.actions),
    }


def treatment(test, arm):
    if arm not in test.arms:
        raise ValueError("Undefined trial arm")
    if arm == "clear":
        return lambda tick: "clear_records" if tick == test.prefix else "intact"
    return "no_recall" if arm == "no_recall" else "intact"


@torch.inference_mode()
def measure(model, seed, worlds, *, task=n.TASK):
    device = model.motors.device
    layout = Layout(worlds, 1, torch.device("cpu"))
    axes = coordinates(seed, worlds, model.codec.spec.keys, device)
    out = {}
    for name, test in conditions(task).items():
        body = adapt(model, test)
        course = TrailCourse(
            test.task, device, exposure=test.exposure, chemistry=test.chemistry
        )
        data, draws = batch(test.task, layout, seed, 0)
        data, draws = data.to(device), draws.to(device)
        original = body.odor_axes
        try:
            for arm in test.arms:
                body.odor_axes = axes if arm == "reflected" else original
                run = course.run(body, data, draws, intervention=treatment(test, arm))
                key = f"{name}.{arm}"
                out[key] = record(run, test)
                if arm == "intact":
                    reference = run.actions[: test.prefix]
                if arm in ("reflected", "clear") and not torch.equal(
                    run.actions[: test.prefix], reference
                ):
                    raise ValueError(f"Actions changed before intervention in {key}")
        finally:
            body.odor_axes = original
    return out


def counts(row, worlds, test):
    data = torch.tensor(row["blocks"])
    if (
        data.shape != (worlds, BLOCKS, 3)
        or data.dtype != torch.long
        or data.min() < 0
        or data[..., 2].max() > test.task.period
        or (
            data[..., :2].sum(-1).cumsum(-1) > test.task.surfaces + torch.arange(BLOCKS)
        ).any()
    ):
        raise ValueError("Invalid intake or movement counts")
    for k in ("prefix", "complete"):
        if len(row[k]) != 64 or any(x not in "0123456789abcdef" for x in row[k]):
            raise ValueError("Invalid action digest")
    if test.exposure.switch is None and row["prefix"] != row["complete"]:
        raise ValueError("Action history changed with the same sense")
    return data


def score(raw, worlds, *, task=n.TASK):
    cases = conditions(task)
    expected = {f"{name}.{arm}" for name, test in cases.items() for arm in test.arms}
    if set(raw) != expected:
        raise ValueError("Incomplete transfer comparison")
    stats = {}
    for name, test in cases.items():
        for arm in test.arms:
            k = f"{name}.{arm}"
            values = counts(raw[k], worlds, test)
            if arm == "intact":
                initial = values
                prefix = raw[k]["prefix"]
            if arm in ("reflected", "clear"):
                stop = test.prefix // test.task.period
                if prefix != raw[k]["prefix"] or not torch.equal(
                    initial[:, :stop], values[:, :stop]
                ):
                    raise ValueError(
                        "The control altered the history preceding a sensory change"
                    )
            block = values.double().mean(0)
            gain, harm, effort = block.unbind(-1)
            net = gain - harm - effort * test.task.cost
            stats[k] = {}
            for label, v in zip(METRICS, (gain, harm, effort, net), strict=True):
                # Prefix and suffix totals, then all individual periods.
                stats[k][label] = [float(v[:4].sum()), float(v[4:].sum()), *v.tolist()]
    return stats


def aggregate(rows, *, repeats=32768):
    arrays = {
        k + "." + label: torch.tensor([r[k][label] for r in rows], dtype=torch.float64)
        for k in rows[0]
        for label in METRICS
    }
    means = {k: v.mean(0).tolist() for k, v in arrays.items()}
    contrast = {}
    for k in rows[0]:
        name, arm = k.split(".")
        if arm == "intact":
            continue
        for label in METRICS:
            contrast[f"{name}.minus_{arm}.{label}"] = (
                arrays[f"{name}.intact.{label}"] - arrays[f"{k}.{label}"]
            )
    flip = contrast["reversal.minus_reflected.net"]
    contrast["reversal.early_minus_late.net"] = flip[:, 6:7] - flip[:, 9:10]
    contrast["dusk.minus_reversal.net"] = contrast["dusk.minus_reflected.net"] - flip
    return {
        "means": means,
        "contrasts": paired_curves(contrast, seed=BOOT, repeats=repeats),
    }


def study(
    out,
    *,
    root=Path("runs/nocturnal"),
    sources=n.SOURCES,
    seeds=n.SEEDS,
    device="cpu",
    resume=False,
    audit=False,
    reproduce=False,
    design=Design(),
    task=n.TASK,
    fit=n.FIT,
    encoder=n.ENCODER,
):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(n.SEEDS):
        raise ValueError("Use distinct fitted actors")
    rows = []
    for seed in seeds:
        start = monotonic()
        model = n.read(
            root,
            seed,
            device="cpu" if audit and not reproduce else device,
            sources=sources,
            fit=fit,
            task=task,
            encoder=encoder,
        )
        world_seed = design.seed + n.SEEDS.index(seed)
        name = f"motor-{seed}.json.gz"
        settings = {
            "seed": seed,
            "world_seed": world_seed,
            "design": asdict(design),
            "cases": {
                k: {**asdict(v), "arms": list(v.arms)}
                for k, v in conditions(task).items()
            },
            "actor": hashlib.sha256((root / name).read_bytes()).hexdigest(),
        }
        path = out / name
        existing = audit or reproduce or (resume and path.exists())
        if existing:
            report = load(path)
            if report["settings"] != settings:
                raise ValueError("Different motor or conditions")
            if reproduce:
                if str(device) != report["device"]:
                    raise ValueError("Use the recorded device for exact replay")
                replay = measure(model, world_seed, design.worlds, task=task)
                if replay != report["observations"]:
                    raise ValueError(f"Replay changed actions or counts for {seed}")
        else:
            report = {
                "settings": settings,
                "device": str(device),
                "torch": str(torch.__version__),
                "observations": measure(model, world_seed, design.worlds, task=task),
            }
        values = score(report["observations"], design.worlds, task=task)
        if not existing:
            save(path, report)
        rows.append(values)
        print(
            seed,
            *[
                (
                    k,
                    round(
                        values[k + ".intact"]["net"][1]
                        - values[k + ".reflected"]["net"][1],
                        4,
                    ),
                )
                for k in ("dusk", "dawn", "reversal", "small")
            ],
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    if (
        tuple(seeds) == n.SEEDS
        and design == Design()
        and task == n.TASK
        and fit == n.FIT
        and encoder == n.ENCODER
    ):
        summary = {
            "seeds": list(seeds),
            "time": ["before", "after", *[f"block{i + 1}" for i in range(BLOCKS)]],
            "fits": rows,
            "main": aggregate(rows[1:]),
        }
        path = out / "summary.json"
        if audit or reproduce:
            if summary != load(path):
                raise ValueError("Results differ from the archived counts")
        else:
            save(path, summary)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/nocturnal"))
    p.add_argument("--out", type=Path, default=Path("runs/nocturnal-eval"))
    p.add_argument("--sources", type=Path, default=n.SOURCES)
    p.add_argument("--seeds", type=int, nargs="+", choices=n.SEEDS, default=n.SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
