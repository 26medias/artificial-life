"""Overlay trajectories of independent bodies exposed to common material proposals."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.neighbors import movement_rates, movement_totals
from alife.core import Engine, Organism
from alife.experiments import neighbors as n
from alife.experiments.archive import load, save
from alife.habitats.commons import Community, LivingMotor
from alife.habitats.retina import CommunityEye

BOOT = 172251
ARMS = ("common", "independent", "mixed")


@dataclass(frozen=True)
class Design:
    groups: int = 128
    bodies: int = 8
    start: int = 32
    steps: int = 224
    seed: int = 172201

    def __post_init__(self):
        if (
            not 2 <= self.bodies <= self.groups
            or self.bodies % 2
            or self.start < n.BASE.life.mature
            or self.steps - self.start < n.RULE.window
            or self.steps > n.BASE.life.lifespan
        ):
            raise ValueError(
                "Check distinct schedules, balanced groups and adult lifetime"
            )


DEFAULT = Design()


class Proposals:
    """Couple specific environmental draws without coupling placement or action."""

    def __init__(self, rng, count, shared=False, *, anchor=None):
        self.rng = rng
        self.count = count
        self.shared = shared
        self.anchor = anchor

    def fork(self, name):
        child = self.rng.fork(name)
        if name in ("placements", "contest", "birth"):
            return child
        share = name in ("spectra", "effects", "sample", "turnover")
        if not share and name != "renew":
            raise ValueError("Unknown community stream " + name)
        return Proposals(child, self.count, share, anchor=self.anchor)

    def _draw(self, fn, rows, *tail, **kwargs):
        groups, rest = divmod(rows, self.count)
        if rest or not self.shared:
            raise ValueError("Draws must cover whole groups of independent worlds")
        proposed = fn(groups, *tail, **kwargs)
        if self.anchor is None:
            return proposed.repeat_interleave(self.count, dim=0)
        # Optional replay comparison. Preserve starting locations while
        # breaking the common schedule for all but one chosen individual.
        if groups < self.count or not 0 <= self.anchor < self.count:
            raise ValueError("Need a valid anchor and enough independent schedules")
        index = torch.arange(rows, device=proposed.device)
        owner = index // self.count + index % self.count - self.anchor
        return proposed[owner % groups]

    def uniform(self, *shape, **kwargs):
        return self._draw(self.rng.uniform, *shape, **kwargs)

    def normal(self, *shape, **kwargs):
        return self._draw(self.rng.normal, *shape, **kwargs)


class PrivateStocks(Community):
    """One world per individual. Only exogenous releases and the catalog can match."""

    def __init__(self, count, reverse, *, anchor=None):
        super().__init__(n.BASE, {n.GROUP: 1})
        self.count = count
        self.reverse = reverse
        self.anchor = anchor

    def start(self, layouts, rng):
        return super().start(layouts, Proposals(rng, self.count, anchor=self.anchor))

    def forward(self, state, intents, rng):
        return super().forward(
            state, intents, Proposals(rng, self.count, anchor=self.anchor)
        )

    def consequences(self, state):
        signs = super().consequences(state)
        return ~signs if self.reverse else signs


def build(brain, count, reverse, *, anchor=None):
    organism = Organism(1, CommunityEye(n.BASE), brain, LivingMotor(n.BASE))
    return Engine(PrivateStocks(count, reverse, anchor=anchor), {n.GROUP: organism})


@torch.inference_mode()
def lives(brain, seed, reverse, design=DEFAULT, device="cpu"):
    engine = build(brain, design.bodies, reverse).to(device)
    shape = (design.groups, design.bodies)
    state = engine.start(design.groups * design.bodies, seed=seed)
    log = []
    births = 0
    for tick in range(design.steps):
        pop = state.groups[n.GROUP]
        result = engine(state)
        record = result.records[n.GROUP]
        births = births + record.newborn.sum()
        if tick >= design.start:
            log.append(
                (pop.body["position"], record.intents["velocity"], pop.alive, pop.age)
            )
        state = result.state
    if births:
        raise ValueError("Unexpected second life in an isolated world")
    return tuple(
        torch.stack(items).squeeze(2).unflatten(1, shape)
        for items in zip(*log, strict=True)
    )


def overlay(left, right, arm):
    """Place the same paths into two sets of groups without changing any trajectory."""
    if arm not in ARMS or len(left) != 4 or len(right) != 4:
        raise ValueError("Expected two sets of lives and a known arrangement")
    _, groups, slots = left[2].shape
    if slots > groups or slots % 2:
        raise ValueError("Cannot assign independent schedules or balanced groups")
    device = left[2].device
    i = torch.arange(slots, device=device)
    group = (torch.arange(groups, device=device)[:, None] + i) % groups

    def arrange(x, y):
        if arm == "independent":
            return x[:, group, i], y[:, group, i]
        if arm == "mixed":
            half = slots // 2
            return (
                torch.cat((x[:, :, :half], y[:, :, half:]), 2),
                torch.cat((y[:, :, :half], x[:, :, half:]), 2),
            )
        return x, y

    pos, step, alive, age = (
        torch.cat(arrange(x, y), 1) for x, y in zip(left, right, strict=True)
    )
    # All original worlds used slot zero. Provide distinct IDs only to analysis.
    uid = torch.where(alive, i, -1)
    return pos, step, uid, age


@torch.inference_mode()
def measure(brain, seed, design=DEFAULT, device="cpu"):
    pair = [lives(brain, seed, reverse, design, device) for reverse in (False, True)]
    return {
        arm: {
            k: v.tolist()
            for k, v in movement_totals(
                n.BASE.box, *overlay(*pair, arm), n.RULE
            ).items()
        }
        for arm in ARMS
    }


def inspect(row, design=DEFAULT):
    worlds = 2 * design.groups
    steps = design.steps - design.start
    if row.keys() != set(ARMS):
        raise ValueError("Incomplete overlay")
    fits = {}
    for arm, entry in row.items():
        if set(entry) != set(n.TRAVEL):
            raise ValueError("Missing movement totals")
        x = {k: torch.tensor(v, dtype=torch.float64) for k, v in entry.items()}
        for k, v in x.items():
            if v.shape != (worlds,) or not v.isfinite().all():
                raise ValueError("Expected finite per-overlay measurements")
            if k not in n.REAL and ((v < 0).any() or not torch.equal(v, v.round())):
                raise ValueError("Invalid movement count")
        if (
            (x["adults"] > steps * design.bodies).any()
            or (x["movers"] > x["adults"]).any()
            or (x["has_peer"] > x["adults"]).any()
            or (x["pairs"] > x["has_peer"] * (design.bodies - 1)).any()
            or (x["near"] > x["pairs"]).any()
            or (x["overlap"] > x["near"]).any()
            or (x["local"] > x["near"]).any()
            or (x["distance"] < 0).any()
            or (x["aligned"].abs() > x["local"] + 1e-6).any()
            or (x["permuted"].abs() > x["local"] + 1e-6).any()
            or (x["trio_windows"] > x["pair_windows"]).any()
            or (x["pair_windows"] > steps - n.RULE.window + 1).any()
            or any((x[k] % 2 != 0).any() for k in ("pairs", "near", "local", "overlap"))
            or any(
                not torch.equal(x[k + "_worlds"], (x[k + "_windows"] > 0).double())
                for k in ("pair", "trio")
            )
        ):
            raise ValueError("Invalid travel in independent worlds")
        totals = {k: float(v.sum()) for k, v in x.items()}
        fits[arm] = {"metrics": movement_rates(totals, worlds), "totals": totals}
    for k in ("adults", "movers"):
        if len({fits[a]["totals"][k] for a in ARMS}) != 1:
            raise ValueError("An overlay changed the set of lives")
    return fits


def summary(fits, *, repeats=32768):
    if set(fits) != set(n.r.SEEDS):
        raise ValueError("Expected the full set of trained actors")
    names = list(fits[n.r.SEEDS[0]]["common"]["metrics"])
    data = {
        arm: torch.tensor(
            [[fits[seed][arm]["metrics"][k] for k in names] for seed in n.r.SEEDS[1:]],
            dtype=torch.float64,
        )
        for arm in ARMS
    }
    data["schedule"] = data["common"] - data["independent"]
    data["agreement"] = data["common"] - data["mixed"]
    return n.matched_report(fits, names, data, seed=BOOT, repeats=repeats)


def study(
    out,
    device="cpu",
    *,
    root=n.ROOT,
    source=n.ev.c.ROOT,
    seeds=n.r.SEEDS,
    design=DEFAULT,
    resume=False,
    audit=False,
    reproduce=False,
):
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(n.r.SEEDS):
        raise ValueError("Use distinct starting actors")
    fits = {}
    for seed in seeds:
        start = monotonic()
        world_seed = design.seed + n.r.SEEDS.index(seed)
        brains, hashes = n.ev.models(
            root, source, seed, ("visible",), "cpu" if audit else device
        )
        settings = {
            "seed": seed,
            "policy": hashes["visible"],
            "world_seed": world_seed,
            "design": asdict(design),
            "habitat": asdict(n.BASE),
            "travel": asdict(n.RULE),
        }
        path = out / f"overlays-{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            data = load(path)
            if data["settings"] != settings:
                raise ValueError("Altered life or policy settings")
        if not reuse or reproduce:
            row = measure(brains["visible"], world_seed, design, device)
            if reproduce and row != data["results"]:
                raise ValueError("Changed overlay results")
            data = {
                "settings": settings,
                "torch": str(torch.__version__),
                "device": str(device),
                "results": row,
            }
        fit = inspect(data["results"], design)
        fits[seed] = fit
        if not reuse:
            save(path, data)
        print(
            seed,
            *(f"{a}={fit[a]['metrics']['excess']:.5f}" for a in ARMS),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    if tuple(seeds) == n.r.SEEDS and design == DEFAULT:
        path = out / "summary.json"
        report = summary(fits)
        if audit or reproduce:
            if load(path) != report:
                raise ValueError("Changed summary")
        else:
            save(path, report)
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=n.ROOT)
    p.add_argument("--source", type=Path, default=n.ev.c.ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/overlays"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=n.r.SEEDS)
    mode = p.add_mutually_exclusive_group()
    for option in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + option, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
