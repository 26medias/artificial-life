"""Train inside a shared physical habitat with live births and deaths."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.core import Engine, Organism
from alife.experiments import competition as c
from alife.experiments import escape
from alife.experiments.archive import load, save
from alife.experiments.navigation import Fit
from alife.habitats.commons import Community, LivingMotor
from alife.habitats.retina import CommunityEye
from alife.learning.optimization import fit_batches
from alife.learning.populations import PopulationTrainer
from alife.learning.windows import Windows

SEEDS = tuple(k + 3000 for k in escape.SEEDS)
OPTICS = ("visible", "transparent", "dark")
MODES = (*OPTICS, "fresh")
GROUP = "residents"
EVENTS = ("touch", "effort", "missed")
SIGNALS = ("secretion", "updated")


@dataclass(frozen=True)
class Protocol:
    population: c.Population = c.Population()
    steps: int = 96
    fit: Fit = Fit(worlds=12, batches=500, reconstruct=0)

    def __post_init__(self):
        if self.steps < 3 or self.fit.reconstruct:
            raise ValueError(
                "Use at least three ticks and a frozen eye without reconstruction loss"
            )


DEFAULT = Protocol()


def build(brain, bodies, protocol=DEFAULT, cfg=c.BASE):
    if brain.spec.rays != cfg.rays or brain.spec.channels != cfg.channels:
        raise ValueError("The eye and the habitat use different spectral layouts")
    pop = protocol.population
    group = Organism(
        pop.capacity, CommunityEye(cfg, bodies=bodies), brain, LivingMotor(cfg)
    )
    return Engine(Community(cfg, {GROUP: pop.founders}), {GROUP: group})


def recent(touch, updated, continues, secretion):
    """Previous two contacts on the body's endocrine clock with no credit across birth."""
    eligible = updated[2:] & continues[1:-1] & continues[:-2]
    target = torch.maximum(touch[1:-1], touch[:-2]).clamp_max(1)
    weight = eligible * (1 + 3 * target.amax(-1))
    error = (target - secretion[2:, ..., :2]).square().mean(-1)
    return (error * weight).sum() / weight.sum().clamp_min(1)


def objective(lives, *, cost=c.BASE.cost, anchor=DEFAULT.fit.anchor):
    touch = lives.events["touch"]
    gain, harm = touch.unbind(-1)
    effort = lives.events["effort"]
    net = gain - harm - cost * effort
    loss, stats = lives.loss(net, gamma=0.97, trace=0.90, entropy_weight=0.002)
    ground = recent(
        touch, lives.signals["updated"], lives.continues, lives.signals["secretion"]
    )
    loss = loss + anchor * ground
    count = lives.active.sum().clamp_min(1)
    stats.update(
        {
            k: v.sum() / count
            for k, v in {
                "net": net,
                "gain": gain,
                "harm": harm,
                "effort": effort,
                "missed": lives.events["missed"],
            }.items()
        }
    )
    stats.update(
        grounding=ground.detach(),
        occupancy=lives.active.float().mean(),
        births=lives.newborn.float().sum() / lives.uid.shape[1],
        deaths=lives.died.float().sum() / lives.uid.shape[1],
    )
    return loss, stats


def optics(mode):
    if mode not in MODES:
        raise ValueError("Unknown optical training treatment")
    return "visible" if mode == "fresh" else mode


def create(seed, mode, protocol=DEFAULT, *, source=c.ROOT):
    if mode not in MODES:
        raise ValueError("Unknown optical training treatment")
    # Pilot starts from the first eye. It never supplies a main actor.
    original = escape.SEEDS[0] if seed == 164001 else seed - 3000
    if mode == "fresh":
        brain = escape.create(original, "history")
        previous = None
    else:
        brain = escape.read(source, "history", original)
        previous = hashlib.sha256(
            (source / f"history-{original}.json.gz").read_bytes()
        ).hexdigest()
    info = escape.settings(
        brain, original, "history", escape.SOURCES, escape.TASK, protocol.fit
    )
    return brain, {
        "seed": seed,
        "mode": mode,
        "initialization": original,
        "previous": previous,
        "protocol": asdict(protocol),
        "habitat": asdict(c.BASE),
        **{k: info[k] for k in ("eye", "spec", "trainable", "frozen", "private_bytes")},
    }


def train(
    seed,
    mode,
    device="cpu",
    *,
    protocol=DEFAULT,
    graph=False,
    every=25,
    source=c.ROOT,
    population_seed=None,
):
    if graph and torch.device(device).type != "cuda":
        raise ValueError("CUDA graph training needs a CUDA device")
    brain, settings = create(seed, mode, protocol, source=source)
    engine = build(brain, optics(mode), protocol).to(device)
    if population_seed is not None:
        settings["population_seed"] = population_seed
    batches = Windows(
        engine,
        protocol.fit.worlds,
        protocol.steps,
        settings.get("population_seed", seed),
    )
    trainer = PopulationTrainer(
        engine,
        GROUP,
        protocol.fit,
        lambda x: objective(x, anchor=protocol.fit.anchor),
        signals=SIGNALS,
        events=EVENTS,
        graph=graph,
    )
    start = monotonic()

    def report(point):
        print(
            seed,
            mode,
            point["batch"],
            *[
                round(point[k], 5)
                for k in (
                    "net",
                    "gain",
                    "harm",
                    "effort",
                    "occupancy",
                    "births",
                    "deaths",
                    "gradient",
                )
            ],
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )

    curve = fit_batches(trainer, batches, every=every, callback=report)
    return {
        **settings,
        "curve": curve,
        "device": str(next(brain.parameters()).device),
        "graph": graph,
        "torch": str(torch.__version__),
        "weights": {k: v.tolist() for k, v in escape.actor(brain).items()},
    }


def validate(
    data, seed, mode, protocol=DEFAULT, *, source=c.ROOT, population_seed=None
):
    if data.get("population_seed") != population_seed:
        raise ValueError("The training population seed changed")
    model, metadata = create(seed, mode, protocol, source=source)
    return escape.restore(model, data, metadata, protocol.fit.batches)


def read(root, seed, mode, *, protocol=DEFAULT, device="cpu", source=c.ROOT):
    return validate(
        load(root / f"{mode}-{seed}.json.gz"), seed, mode, protocol, source=source
    ).to(device)


def study(
    out,
    device="cpu",
    *,
    seeds=SEEDS,
    modes=MODES,
    protocol=DEFAULT,
    source=c.ROOT,
    graph=False,
    resume=False,
    audit=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not modes
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Use distinct population seeds and controllers")
    for seed in seeds:
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            if audit or (resume and path.exists()):
                read(out, seed, mode, protocol=protocol, source=source)
                continue
            data = train(
                seed, mode, device, protocol=protocol, graph=graph, source=source
            )
            validate(data, seed, mode, protocol, source=source)
            save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/residents"))
    p.add_argument("--source", type=Path, default=c.ROOT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
