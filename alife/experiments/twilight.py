"""Branch a moving life to test sensory weights acquired along its own path."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Layout
from alife.experiments import escape
from alife.experiments import evaluate_coincidence as probes
from alife.experiments import evaluate_nocturnal as ev
from alife.experiments import nocturnal as n
from alife.experiments import rewiring as r
from alife.experiments.archive import load, save
from alife.habitats.vapor import CHEMISTRY, Exposure
from alife.learning.encounters import batch
from alife.learning.vapor import TrailCourse
from alife.neural.memory import Episodes
from alife.neural.recall import Mobility
from alife.neural.twilight import LearningNavigator

BOOT = 169151
ROOT = Path("results/nocturnal/policies")
BASE = ("paired", "zero", "shifted")
ARMS = (*BASE, "reconnected", "donor", "clear")
SEEDS = n.SEEDS


@dataclass(frozen=True)
class Design:
    worlds: int = 2048
    seed: int = 169031
    probe: int = 169051

    def __post_init__(self):
        if self.worlds < 2 or abs(self.seed - self.probe) < len(SEEDS):
            raise ValueError("Use distinct probe schedules and at least two lives")


@dataclass(frozen=True)
class Trial:
    test: ev.Test
    frames: int = 4
    rate: float = 0.1


def conditions(task=n.TASK):
    if task.steps != 8 * task.period:
        raise ValueError("Require eight equal periods")
    test = ev.Test(task, Exposure("both", task.steps // 2), BASE)
    return {
        "ordinary": Trial(replace(test, arms=ARMS)),
        "fast": Trial(test, rate=0.5),
        "current": Trial(test, frames=1),
        "brief": Trial(replace(test, chemistry=replace(CHEMISTRY, releases=1))),
        "drift": Trial(replace(test, task=replace(task, aim=False))),
        "reversal": Trial(replace(test, task=replace(task, reverse=True))),
        "small": Trial(
            replace(
                test,
                task=replace(task, rays=32, radius=0.05),
                chemistry=replace(CHEMISTRY, sites=3),
            )
        ),
    }


def controller(source, trial):
    task, c = trial.test.task, trial.test.chemistry
    config = replace(source.spec, rays=task.rays, sites=c.sites)
    if not isinstance(config, Mobility):
        raise ValueError("Expected an episodic motor")
    with torch.random.fork_rng(devices=[]):
        model = LearningNavigator(
            task.channels, c.compounds, config, frames=trial.frames, rate=trial.rate
        )
    model.load_state_dict(escape.actor(source), strict=True)
    return model.to(source.motors.device).eval().requires_grad_(False)


def reconstruct(link, weights, readings, shift=0):
    """Observer reconstruction using only sensory pairs recorded before the switch."""
    result = torch.zeros_like(weights)
    counts = torch.zeros_like(weights[..., 0, 0], dtype=torch.long)
    for i, pair in enumerate(readings):
        old = readings[(i + shift) % len(readings)]["odor"]
        now = pair["light"]
        counts += (old != 0).any(-1) & (now != 0).any(-1)
        result = link.observe(result, old, now)
    return result, counts


def alternatives(model, memory, readings, order, shuffled, *, full=True):
    original = memory["association"]
    same, active = reconstruct(model.link, original, readings)
    if not torch.equal(same, original):
        raise ValueError("The private association differs from a local-only replay")
    shifted, second = reconstruct(model.link, original, readings, len(readings) // 2)
    arms = {"paired": original, "zero": torch.zeros_like(original), "shifted": shifted}
    if full:
        arms.update(
            reconnected=original.gather(
                -2, shuffled[:, None, :, None].expand_as(original)
            ),
            donor=r.transplant(original.roll(1, 0), order.roll(1, 0), order),
            clear=original,
        )
    return arms, torch.cat([active, second], -1)


def transfer(model, maps, order, layout, seed):
    """Take only the map into an independent, two-contact stationary assay."""
    past, sign, identity = probes.contacts(r.SCENE, layout, seed, 0)
    store = Episodes(r.SCENE.window.channels, 1, 2, recency=0.0).to(layout.device)
    state = probes.remember(store, layout, [r.visual(p["light"]) for p in past], sign)
    query = probes.probes(r.SCENE, identity, seed, 0, "ordinary")
    values = [r.chemical(x["odor"], order) for x in query]
    out = {}
    for name, weights in maps.items():
        # The 'clear' arm is identical here. Fresh records come from the new test.
        if name == "clear":
            continue
        keys = [model.link(weights, y[:, None])[:, 0] for y in values]
        out[name] = probes.responses(store, state, keys, sign).double().mean(0).tolist()
    return out


@torch.inference_mode()
def measure(source, trial, seed, worlds, *, probe_seed=None):
    test = trial.test
    task = test.task
    model = controller(source, trial)
    device = model.motors.device
    cpu = Layout(worlds, 1, torch.device("cpu"))
    data, draws = batch(task, cpu, seed, 0)
    data, draws = data.to(device), draws.to(device)
    order, permutation = (
        r.wiring(cpu, test.chemistry.compounds, seed, 0, k).to(device) for k in (0, 1)
    )
    course = TrailCourse(task, device, exposure=test.exposure, chemistry=test.chemistry)
    course.eye.wire(order[:, None])
    views = []

    def record(t, obs, memory):
        views.append(model.summaries(obs, memory)[1])

    day, state = course.segment(
        model, course.begin(model, data), test.prefix, draws, observe=record
    )
    maps, active = alternatives(
        model, state.memory, views, order, permutation, full=test.arms == ARMS
    )
    result = {"updates": active.tolist(), "arms": {}}
    if probe_seed is not None:
        result["transfer"] = transfer(model, maps, order, data.layout, probe_seed)
    for arm in test.arms:
        fork = replace(state, memory={**state.memory, "association": maps[arm]})
        tail, _ = course.segment(
            model, fork, task.steps, draws, intervention=ev.treatment(test, arm)
        )
        if not torch.equal(tail.memory["association"], maps[arm]):
            raise ValueError("The link changed without a visual observation")
        result["arms"][arm] = ev.record(day.followed_by(tail), test)
    return result


def score(raw, worlds, *, task=n.TASK):
    tests = conditions(task)
    if set(tests) != set(raw):
        raise ValueError("Expected every environment")
    out = {}
    for name, trial in tests.items():
        test = trial.test
        row = raw[name]
        if set(row["arms"]) != set(test.arms):
            raise ValueError("Expected all switch interventions")
        updates = torch.tensor(row["updates"])
        if (
            updates.shape != (worlds, 2)
            or updates.dtype != torch.long
            or updates.min() < 0
            or updates.max() > test.prefix
            or (updates[:, 0] > test.prefix - 1).any()
        ):
            # The field is empty at birth, before the first deposit.
            raise ValueError("Invalid number of paired observations")
        out[name + ".updates"] = updates.double().mean(0).tolist()
        actions = row["arms"]["paired"]["prefix"]
        for arm in test.arms:
            v = row["arms"][arm]
            counts = ev.counts(v, worlds, test)
            if arm == "paired":
                earlier = counts[:, :4]
            if actions != v["prefix"] or not torch.equal(earlier, counts[:, :4]):
                raise ValueError("Intervention changed the first half of a life")
            gain, harm, effort = counts.double().mean(0).unbind(-1)
            net = gain - harm - test.task.cost * effort
            for label, z in zip(ev.METRICS, (gain, harm, effort, net), strict=True):
                out[f"{name}.{arm}.{label}"] = [
                    float(z[:4].sum()),
                    float(z[4:].sum()),
                    *z.tolist(),
                ]
    transfer = raw["ordinary"]["transfer"]
    if set(transfer) != set(ARMS) - {"clear"}:
        raise ValueError("Missing stationary map test")
    for arm, values in transfer.items():
        x = torch.tensor(values, dtype=torch.float64)
        if (
            x.shape != (4,)
            or not x.isfinite().all()
            or x.abs().max() > 1
            or x[[0, 2, 3]].min() < 0
            or x[1].abs() > x[2] + 1e-6
            or x[3] > x[0]
            or (arm == "zero" and (x[0] != 0.5 or x[1] != 0 or x[3] != 0.25))
        ):
            raise ValueError("Invalid transfer test")
        out["transfer." + arm] = values
    return out


def summarize(fits, *, repeats=32768):
    data = {
        k: torch.tensor([row[k] for row in fits], dtype=torch.float64) for k in fits[0]
    }
    stats = {}
    for k, v in data.items():
        parts = k.split(".")
        if parts[1] == "updates":
            continue
        if parts[1] != "paired":
            base = k.replace("." + parts[1], ".paired", 1)
            stats[k.replace("." + parts[1], ".minus_" + parts[1], 1)] = data[base] - v
    for name in ("fast", "current", "brief", "drift", "reversal", "small"):
        stats[name + ".relative.net"] = (
            stats[name + ".minus_zero.net"] - stats["ordinary.minus_zero.net"]
        )
    return {
        "means": {k: v.mean(0).tolist() for k, v in data.items()},
        "contrasts": paired_curves(stats, seed=BOOT, repeats=repeats),
    }


def study(
    out,
    *,
    root=ROOT,
    sources=n.SOURCES,
    device="cpu",
    seeds=SEEDS,
    resume=False,
    audit=False,
    reproduce=False,
    design=Design(),
    task=n.TASK,
    fit=n.FIT,
    encoder=n.ENCODER,
):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(SEEDS):
        raise ValueError("Use distinct motor seeds")
    fits = []
    cases = conditions(task)
    for seed in seeds:
        start = monotonic()
        file = f"motor-{seed}.json.gz"
        model = n.read(
            root,
            seed,
            device=device if not audit or reproduce else "cpu",
            sources=sources,
            task=task,
            fit=fit,
            encoder=encoder,
        )
        index = SEEDS.index(seed)
        settings = {
            "seed": seed,
            "actor": hashlib.sha256((root / file).read_bytes()).hexdigest(),
            "design": asdict(design),
            "world_seed": design.seed + index,
            "probe_seed": design.probe + index,
            "cases": {
                k: {**asdict(t), "test": {**asdict(t.test), "arms": list(t.test.arms)}}
                for k, t in cases.items()
            },
            "probe_scene": asdict(r.SCENE),
        }
        path = out / file
        existing = audit or reproduce or (resume and path.exists())
        if existing:
            report = load(path)
            if report["settings"] != settings:
                raise ValueError("Mismatched schedules or training source")
            if reproduce and report["device"] != str(device):
                raise ValueError("Exact replay requires the recorded device")
        else:
            report = {
                "settings": settings,
                "observations": {},
                "device": str(device),
                "torch": str(torch.__version__),
            }
        if not existing or reproduce:
            for k, trial in cases.items():
                sample = measure(
                    model,
                    trial,
                    design.seed + index,
                    design.worlds,
                    probe_seed=design.probe + index if k == "ordinary" else None,
                )
                if reproduce:
                    if report["observations"][k] != sample:
                        raise ValueError(f"Different replay for {seed} in {k}")
                else:
                    report["observations"][k] = sample
        row = score(report["observations"], design.worlds, task=task)
        if not existing:
            save(path, report)
        fits.append(row)
        print(
            seed,
            *[(k, round(row["ordinary." + k + ".net"][1], 4)) for k in ARMS],
            "new",
            round(row["transfer.paired"][0], 4),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    if (
        tuple(seeds) == SEEDS
        and task == n.TASK
        and design == Design()
        and fit == n.FIT
        and encoder == n.ENCODER
    ):
        summary = {
            "seeds": list(SEEDS),
            "time": ["before", "after", *[f"block{i + 1}" for i in range(8)]],
            "transfer": list(probes.MEASURES),
            "updates": ["paired", "shifted"],
            "fits": fits,
            "main": summarize(fits[1:]),
        }
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != summary:
                raise ValueError("Estimates differ from the archive")
        else:
            save(path, summary)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--sources", type=Path, default=n.SOURCES)
    p.add_argument("--out", type=Path, default=Path("runs/twilight"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
