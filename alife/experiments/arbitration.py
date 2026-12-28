"""Can reinforcement learning regulate the use of an acquired sensory association?"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from alife.core import Engine, Organism
from alife.experiments import daylight as d
from alife.experiments.archive import load, save
from alife.habitats.daylight import Daylight, EmittingCommunity, WiredMotor
from alife.habitats.encounters import Motor
from alife.habitats.vapor import Alternating, Exposure, TrailsHabitat
from alife.learning.optimization import fit_batches
from alife.learning.paired import Cohort, JointTrainer
from alife.learning.windows import Windows
from alife.neural.arbitration import Arbitration, Gate

SEEDS = d.SEEDS
MODES = ("pool", "direct")
CHEM = replace(d.CHEMISTRY, releases=7)
SOLO = d.t.n.TASK
SHARED = d.c.BASE
EMISSION = 0.05
SEED = 174101
SINGLE = "subject"
LABELS = (
    "gain",
    "harm",
    "speed",
    "fatigue",
    "level",
    "contrast",
    "variation",
    "forward",
    "full_value",
    "full_match",
    "plain_value",
    "plain_match",
    "full_move",
    "plain_move",
    "disagreement",
)


@dataclass(frozen=True)
class Training:
    batches: int = 400
    single: int = 128
    communities: int = 12
    steps: int = 96
    lr: float = 0.006
    max_norm: float = 1.0

    def __post_init__(self):
        if (
            min(self.batches, self.single, self.communities, self.lr, self.max_norm)
            <= 0
            or not 48 < self.steps <= SOLO.steps
        ):
            raise ValueError(
                "Use positive batches, learning settings and at least one dark step"
            )


DEFAULT = Training()


class Reading(nn.Module):
    """Features of the local plume, body and two proposals. No world or clock ID."""

    def forward(self, obs, first, second):
        x = obs["odor"]
        level = x.norm(dim=-1)
        mean = level.mean(-1)
        high = level.amax(-1)
        spread = (high - level.amin(-1)) / (high + 1e-6)
        variation = (x - x.mean(-2, keepdim=True)).norm(dim=-1).mean(-1) / (mean + 1e-6)
        v = obs["velocity"] / 0.065
        forward = (v * first["direction"]).sum(-1)
        a = first["logits"].softmax(-1)
        b = second["logits"].softmax(-1)
        return torch.cat(
            (
                obs["feedback"],
                torch.stack(
                    (
                        v.norm(dim=-1),
                        obs["fatigue"],
                        mean.log1p(),
                        spread,
                        variation,
                        forward,
                    ),
                    -1,
                ),
                first["recall"],
                second["recall"],
                torch.stack(
                    (1 - a[..., 0], 1 - b[..., 0], 0.5 * (a - b).abs().sum(-1)), -1
                ),
            ),
            -1,
        )


class Wired(Motor):
    def develop(self, layout, placement, genes, rng):
        order = rng.fork("wiring").uniform(*layout.shape, CHEM.compounds).argsort(-1)
        return {**super().develop(layout, placement, genes, rng), "wiring": order}


def sparse(brain, *, task=SOLO, chem=CHEM, cycle=d.LIGHT):
    if (
        chem.compounds != CHEM.compounds
        or not 0 < cycle.day < task.steps <= cycle.period
    ):
        raise ValueError("An isolated trial must include one day followed by darkness")
    world = TrailsHabitat(task, chem)
    eye = Alternating(task, Exposure("both", cycle.day), chem)
    group = Organism(1, eye, brain, Wired(task))
    return Engine(world, {SINGLE: group})


def crowded(
    brain,
    *,
    cfg=SHARED,
    chem=CHEM,
    cycle=d.LIGHT,
    population=d.DEFAULT.population,
    emission=EMISSION,
    genome=None,
):
    world = EmittingCommunity(
        cfg, {d.GROUP: population.founders}, chem, emission=emission
    )
    group = Organism(
        population.capacity,
        Daylight(cfg, chem, cycle),
        brain,
        WiredMotor(cfg, chem.compounds),
        genome,
    )
    return Engine(world, {d.GROUP: group})


def create(seed, mode, root=d.t.ROOT, *, trial=None, initial=None):
    if seed not in SEEDS or mode not in MODES:
        raise ValueError("Unknown starting motor or gate")
    source = d.t.n.read(root, seed)
    if trial is None:
        trial = d.t.conditions()["ordinary"]
    first = d.t.controller(source, trial)
    second = d.t.controller(source, replace(trial, rate=0.0))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(
            SEED + SEEDS.index(seed) if initial is None else initial
        )
        return Arbitration(first, second, Reading(), Gate(len(LABELS), read=mode))


def objective(lives):
    gain, harm = lives.events["touch"].unbind(-1)
    effort = lives.events["effort"]
    reward = gain - harm - SHARED.cost * effort
    loss, metrics = lives.loss(reward, gamma=0.97, trace=0.90, entropy_weight=0.0)
    active = lives.active[d.LIGHT.day :]
    count = active.sum().clamp_min(1)
    for name, v in (
        ("net", reward),
        ("gain", gain),
        ("harm", harm),
        ("effort", effort),
        ("weight", lives.signals["weight"]),
    ):
        metrics[name] = (v[d.LIGHT.day :] * active).sum() / count
    return loss, metrics


def trainer(brain, index, fit=DEFAULT, *, graph=False):
    device = next(brain.gate.parameters()).device
    if graph and device.type != "cuda":
        raise ValueError("Graph capture requires CUDA")
    if SHARED.cost != SOLO.cost:
        raise ValueError("Use matching movement costs for shared training")
    a = sparse(brain).to(device)
    b = crowded(brain).to(device)
    left = Cohort(Windows(a, fit.single, fit.steps, index), SINGLE)
    right = Cohort(Windows(b, fit.communities, fit.steps, index + 100), d.GROUP)
    return JointTrainer(
        brain.gate,
        fit,
        left,
        right,
        objective,
        graph=graph,
        signals=("weight",),
        events=("touch", "effort"),
    )


def settings(brain, seed, mode, root, fit, index):
    chemistry = asdict(CHEM)
    del chemistry["window"]
    path = root / f"motor-{seed}.json.gz"
    return {
        "seed": seed,
        "mode": mode,
        "initial": index,
        "windows": [index, index + 100],
        "motor": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fit": asdict(fit),
        "gate": asdict(brain.gate.spec),
        "inputs": list(LABELS),
        "chemistry": chemistry,
        "sparse": asdict(SOLO),
        "shared": asdict(SHARED),
        "population": asdict(d.DEFAULT.population),
        "cycle": asdict(d.LIGHT),
        "emission": EMISSION,
        "parameters": sum(p.numel() for p in brain.gate.parameters()),
    }


def train(
    seed,
    mode,
    device="cpu",
    *,
    root=d.t.ROOT,
    fit=DEFAULT,
    graph=False,
    every=25,
    index=None,
):
    index = SEED + SEEDS.index(seed) if index is None else index
    brain = create(seed, mode, root, initial=index).to(device)
    cfg = settings(brain, seed, mode, root, fit, index)
    start = monotonic()
    routine = trainer(brain, index, fit, graph=graph)

    def log(row):
        print(
            seed,
            mode,
            row["batch"],
            *(
                round(row[a + "." + b], 6)
                for a in ("first", "second")
                for b in ("net", "weight")
            ),
            "grad",
            round(row["gradient"], 5),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )

    curve = fit_batches(routine, routine.batch, every=every, callback=log)
    if torch.device(device).type == "cuda":
        print(
            "peak allocated MiB",
            int(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
    return {
        "settings": cfg,
        "graph": graph,
        "device": str(device),
        "torch": str(torch.__version__),
        "curve": curve,
        "gate": {k: v.tolist() for k, v in brain.gate.state_dict().items()},
    }


def restore(data, seed, mode, root, fit=DEFAULT, *, index=None):
    index = SEED + SEEDS.index(seed) if index is None else index
    brain = create(seed, mode, root, initial=index)
    curve = data["curve"]
    if (
        data["settings"] != settings(brain, seed, mode, root, fit, index)
        or not curve
        or curve[0]["batch"] < 1
        or curve[-1]["batch"] != fit.batches
        or any(a["batch"] >= b["batch"] for a, b in zip(curve, curve[1:], strict=False))
        or not torch.tensor([list(v.values()) for v in curve]).isfinite().all()
    ):
        raise ValueError("Changed training conditions or curve")
    reference = brain.gate.state_dict()
    raw = data["gate"]
    if raw.keys() != reference.keys():
        raise ValueError("Expected only the trained gate and fixed kinetic buffers")
    state = {k: torch.tensor(raw[k], dtype=v.dtype) for k, v in reference.items()}
    for k, v in state.items():
        if (
            v.shape != reference[k].shape
            or not v.isfinite().all()
            or ("kinetics." in k and not torch.equal(v, reference[k]))
        ):
            raise ValueError("Invalid trained weights or changed kinetics")
    brain.gate.load_state_dict(state)
    return brain.eval().requires_grad_(False)


def read(out, seed, mode, *, root=d.t.ROOT, device="cpu", fit=DEFAULT):
    return restore(load(out / f"{mode}-{seed}.json.gz"), seed, mode, root, fit).to(
        device
    )


def study(
    out,
    device="cpu",
    *,
    root=d.t.ROOT,
    seeds=SEEDS,
    modes=MODES,
    fit=DEFAULT,
    graph=False,
    resume=False,
    audit=False,
):
    if (
        not seeds
        or not modes
        or set(seeds) - set(SEEDS)
        or set(modes) - set(MODES)
        or len(set(seeds)) != len(seeds)
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Choose distinct available motors and gates")
    for seed in seeds:
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            if audit or (resume and path.exists()):
                read(out, seed, mode, root=root, fit=fit)
                continue
            data = train(seed, mode, device, root=root, fit=fit, graph=graph)
            restore(data, seed, mode, root, fit)
            save(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/arbitration"))
    parser.add_argument("--root", type=Path, default=d.t.ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--graph", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", action="store_true")
    action.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
