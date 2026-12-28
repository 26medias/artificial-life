"""Test the same voluntary intake policies on spatial bodies with limited energy."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.core import Controller, Decision, Engine, Organism, RandomStream
from alife.experiments.appraisal import SEEDS, read
from alife.experiments.archive import load, save
from alife.habitats.mosaic import Texture
from alife.habitats.network import links
from alife.habitats.regions import (
    Deposits,
    MarkedNetwork,
    NearbyMarks,
    Reach,
    Regions,
    Traverse,
)
from alife.habitats.resource import Budget
from alife.neural.appraisal import MODES
from alife.neural.sites import categorical
from alife.spatial import Box, Grid

BODIES = ("rooted", "walker", "spatial", "graph")
TESTS = ("usual", "shuffled", "full", "no_recall", "clamp")
ROUTE_TESTS = ("no_return", "no_alternative", "full_no_return", "full_no_alternative")
BOOT_SEED = 111049
GROUP = "subjects"


def conditions(kind, trained=True):
    if not trained:
        return TESTS[:3]
    return (*TESTS, *ROUTE_TESTS) if kind == "walker" else TESTS


@dataclass(frozen=True)
class Life:
    worlds: int = 256
    steps: int = 96
    seed: int = 111031
    initial: float = 5.0
    limit: float = 9.0
    maintenance: float = 0.10
    movement: float = 0.04
    noise: float = 0.025
    regrowth: float = 0.12

    def __post_init__(self):
        if (
            min(self.worlds, self.steps) < 1
            or min(self.maintenance, self.movement, self.noise) < 0
            or not 0 < self.initial <= self.limit
            or not 0 <= self.regrowth <= 1
        ):
            raise ValueError("Invalid life history")

    def budget(self):
        return Budget(
            founder_energy=self.initial,
            capacity=self.limit,
            lifespan=self.steps + 1,
            reproduce=False,
            birth_at=0.9 * self.limit,
            transfer=0.25 * self.limit,
        )


class Intervention(Controller):
    """Use the same actor sampling stream in every arm."""

    def __init__(self, model, condition):
        super().__init__()
        self.model, self.condition = model, condition
        self.blocked = None

    def initial(self, layout, genes):
        return {} if self.model is None else self.model.initial(layout, genes)

    def forward(self, observations, memory, genes, rng):
        x = observations["sites"]
        draw = rng.uniform(*x.shape[:2], dtype=x.dtype)
        if self.model is None:
            choice = (draw * (x.shape[2] + 1)).long().clamp_max(x.shape[2])
            return Decision({"intake": choice}, {}, {})
        clamp = (
            torch.full_like(memory["pool"], 0.5) if self.condition == "clamp" else None
        )
        proposal = self.model.step(
            observations,
            memory,
            draw=draw,
            levels=clamp,
            block_recall=self.condition == "no_recall",
        )
        if self.blocked is None:
            return proposal
        # The intervention is applied outside the decision network. Only the
        # action that is actually taken determines next tick's private record.
        raw = proposal.signals["probability"]
        blocked = torch.cat([torch.zeros_like(self.blocked[..., :1]), self.blocked], -1)
        valid = raw.masked_fill(blocked, 0.0)
        allowed = valid / valid.sum(-1, keepdim=True).clamp_min(
            torch.finfo(raw.dtype).tiny
        )
        probability = torch.where(blocked.any(-1, keepdim=True), allowed, raw)
        choice = categorical(probability, draw)
        # Rounding of a unit CDF must never select a forbidden final site.
        choice = choice.masked_fill(
            blocked.gather(-1, choice.unsqueeze(-1)).squeeze(-1), 0
        )
        actual = self.model.step(observations, memory, forced=choice)
        logp = probability.clamp_min(torch.finfo(raw.dtype).tiny).log()
        return Decision(
            actual.actions,
            actual.memory,
            {
                **actual.signals,
                "probability": probability,
                "logp": logp.gather(-1, choice[..., None]).squeeze(-1),
                "entropy": -(probability * logp).sum(-1),
            },
        )


def build(model, kind, condition, cfg, *, debug=False):
    if kind not in BODIES or condition not in conditions(kind, model is not None):
        raise ValueError("Unknown foraging assay")
    field = Deposits(shuffled=condition == "shuffled")
    kwargs = {
        "founders": {GROUP: 1},
        "budget": cfg.budget(),
        "field": field,
        "regrowth": 1.0 if condition.startswith("full") else cfg.regrowth,
        "stock": 1.0,
    }
    costs = {"maintenance": cfg.maintenance, "uptake": 1.0, "work": cfg.movement}
    if kind == "graph":
        world = MarkedNetwork(links(100, (-4, -1, 1, 4)), **kwargs)
        sensor = NearbyMarks(noise=cfg.noise)
        body = Traverse(**costs)
    else:
        d = 3 if kind == "spatial" else 2
        length = 6 if d == 3 else 10
        grid = Grid(Box((float(length),) * d, True), (length,) * d)
        world = Regions(grid, **kwargs)
        sensor = Texture(grid, noise=cfg.noise)
        offsets = torch.cat([torch.eye(d), -torch.eye(d)])
        body = Reach(offsets, rooted=kind == "rooted", **costs)
    subject = Organism(1, sensor, Intervention(model, condition), body)
    return Engine(world, {GROUP: subject}, debug=debug)


def destination(world, state, intent):
    # Keep terminal contacts. The runtime zeroes a body after death.
    moved = world.travel(state.fields, state.groups[GROUP].body, intent)
    if "node" in moved:
        return moved["node"]
    return world.grid.cell_index(moved["contact"])


def restrict(endpoints, former, latest, rng):
    """Identify a possible return and one paired alternative without seeing yields."""
    back = endpoints == former[..., None]
    other = (~back) & (endpoints != latest[..., None])
    eligible = (
        (former >= 0)
        & (latest >= 0)
        & (former != latest)
        & (back.sum(-1) == 1)
        & other.any(-1)
    )
    scores = rng.uniform(*other.shape).masked_fill(~other, -1)
    picked = scores.argmax(-1, keepdim=True)
    alternative = torch.zeros_like(other).scatter_(-1, picked, True)
    return eligible, back & eligible[..., None], alternative & eligible[..., None]


@torch.inference_mode()
def observe(sim, cfg):
    state = sim.start(cfg.worlds, seed=cfg.seed)
    entries = []
    subject = sim.groups[GROUP]
    actor = subject.controller
    walker = (
        isinstance(subject.body, Reach)
        and not subject.body.rooted
        and sim.habitat.grid.box.dim == 2
    )
    for t in range(cfg.steps):
        body = state.groups[GROUP]
        eligible = torch.zeros_like(body.alive)
        if walker and t >= 2:
            points = subject.sensor.positions(body.body)
            endpoints = sim.habitat.grid.cell_index(points)
            active, back, other = restrict(
                endpoints,
                entries[-2]["site"],
                entries[-1]["site"],
                RandomStream(cfg.seed, points.device, "restriction", str(t)),
            )
            eligible = active & body.alive
            if actor.condition in ROUTE_TESTS:
                actor.blocked = back if actor.condition.endswith("no_return") else other
        else:
            actor.blocked = None
        frame = sim(state)
        record = frame.records[GROUP]
        active = record.uid >= 0
        opened = record.actions["intake"] != 0
        dest = destination(sim.habitat, state, record.intents)
        entries.append(
            {
                "alive": active,
                "eligible": eligible,
                "intake": opened,
                "gain": record.events["gain"],
                "harm": record.events["harm"],
                "site": torch.where(opened, dest, -1),
            }
        )
        state = frame.state

    def stack(k):
        return torch.stack([r[k] for r in entries]).squeeze(-1)

    sites = stack("site")
    ordered = sites.sort(0).values
    distinct = (
        (ordered >= 0) & torch.cat([ordered[:1] >= 0, ordered[1:] != ordered[:-1]])
    ).sum(0)
    eligible = (
        (sites[2:] >= 0)
        & (sites[1:-1] >= 0)
        & (sites[:-2] >= 0)
        & (sites[1:-1] != sites[:-2])
    )
    repeat = (sites[2:] == sites[:-2]) & eligible
    closed = stack("alive") & ~stack("intake")
    time = torch.arange(1, cfg.steps + 1, device=closed.device)[:, None]
    length = time - (time * ~closed).cummax(0).values
    return {
        "alive": stack("alive").sum(0),
        "eligible": stack("eligible").sum(0),
        "survived": state.groups[GROUP].size.long(),
        "intake": stack("intake").sum(0),
        "longest_refusal": length.amax(0),
        "gain": stack("gain").double().sum(0),
        "harm": stack("harm").double().sum(0),
        "visited": distinct,
        "reversals": repeat.sum(0),
        "triples": eligible.sum(0),
    }


def reduce(data, cfg):
    x = {k: torch.tensor(v, dtype=torch.float64) for k, v in data.items()}
    expected = {
        "alive",
        "eligible",
        "survived",
        "intake",
        "longest_refusal",
        "gain",
        "harm",
        "visited",
        "reversals",
        "triples",
    }
    if set(x) != expected or any(
        not x[k].eq(x[k].round()).all() for k in expected - {"gain", "harm"}
    ):
        raise ValueError("Missing measurements or nonintegral event counts")
    if any(
        v.shape != (cfg.worlds,) or not v.isfinite().all() or v.min() < 0
        for v in x.values()
    ):
        raise ValueError("Invalid life record")
    alive = x["alive"]
    opened = x["intake"]
    if (
        (alive < 1).any()
        or (alive > cfg.steps).any()
        or (x["survived"] > 1).any()
        or (x["survived"] * cfg.steps > alive).any()
        or (x["visited"] > opened).any()
        or ((x["visited"] > 0) != (opened > 0)).any()
        or (x["eligible"] > (opened - 1).clamp_min(0)).any()
        or ((x["longest_refusal"] == 0) != (opened == alive)).any()
        or (opened + x["longest_refusal"] > alive).any()
        or (x["reversals"] > x["triples"]).any()
        or (x["triples"] > (opened - 2).clamp_min(0)).any()
        or (x["gain"] + x["harm"] > opened + 1e-5).any()
    ):
        raise ValueError("Inconsistent resource or survival ledger")
    n = float(alive.sum())
    return {
        "time": float(alive.mean()),
        "terminal": float(x["survived"].mean()),
        "eligible": float(x["eligible"].mean()),
        "refusal": 1 - float(opened.sum()) / n,
        "longest_refusal": float(x["longest_refusal"].mean()),
        "visited": float(x["visited"].mean()),
        "gain": float(x["gain"].sum()) / n,
        "harm": float(x["harm"].sum()) / n,
        "net": float((x["gain"] - x["harm"]).sum()) / n,
        "intake_fraction": float((x["gain"] + x["harm"]).sum())
        / max(1, float(opened.sum())),
        "backtrack": float(x["reversals"].sum()) / max(1, float(x["triples"].sum())),
    }


def evaluate(model, kind, condition, cfg, device):
    sim = build(model, kind, condition, cfg).to(device)
    return {k: v.cpu().tolist() for k, v in observe(sim, cfg).items()}


def aggregates(items):
    cases = {}
    for mode in dict.fromkeys(r["mode"] for r in items):
        rows = [r["bodies"] for r in items if r["mode"] == mode]
        group = {}
        for body, conditions_for_body in rows[0].items():
            tests = {}
            for treatment in conditions_for_body:
                values = [r[body][treatment] for r in rows]
                tests[treatment] = {
                    k: sum(v[k] for v in values) / len(values) for k in values[0]
                }
            group[body] = tests
        cases[mode] = group
    effects = {}
    focal = [r["bodies"]["walker"] for r in items if r["mode"] == "grounded"]
    if focal:

        def difference(a, b):
            return [r[a]["time"] - r[b]["time"] for r in focal]

        for condition in ("shuffled", "no_recall", "clamp"):
            effects[condition + "_minus_usual"] = paired_estimate(
                difference(condition, "usual"), seed=BOOT_SEED
            )
        partial = difference("no_return", "no_alternative")
        full = difference("full_no_return", "full_no_alternative")
        effects["restricted"] = paired_estimate(partial, seed=BOOT_SEED)
        effects["restricted_full"] = paired_estimate(full, seed=BOOT_SEED)
        effects["full_minus_limited"] = paired_estimate(
            [a - b for a, b in zip(full, partial, strict=True)], seed=BOOT_SEED
        )
    return {"means": cases, "effects": effects}


def verify(packet, cfg, mode, seed):
    if (
        packet["life"] != asdict(cfg)
        or packet["seed"] != seed
        or packet["mode"] != mode
        or set(packet["bodies"]) != set(BODIES)
    ):
        raise ValueError("Mismatched physical test")
    output = {}
    for kind, cases in packet["bodies"].items():
        if set(cases) != set(conditions(kind, mode != "uniform")):
            raise ValueError("Missing physical intervention")
        if mode == "fixed" and cases["usual"] != cases["clamp"]:
            raise ValueError("Clamping changed a fixed policy")
        output[kind] = {k: reduce(v, cfg) for k, v in cases.items()}
        if kind != "walker" and any(any(v["eligible"]) for v in cases.values()):
            raise ValueError("Route eligibility only applies to planar walkers")
    return {"seed": seed, "mode": mode, "bodies": output}


def sequence(modes, seeds):
    return [(None, "uniform")] + [(seed, mode) for seed in seeds for mode in modes]


def tag(mode, seed):
    return f"{mode}-{seed}.json.gz" if seed is not None else "uniform.json.gz"


def study(root, out, device, cfg=Life(), *, seeds=SEEDS, modes=MODES, resume=False):
    rows = []
    start = monotonic()
    for seed, mode in sequence(modes, seeds):
        path = out / tag(mode, seed)
        if resume and path.exists():
            packet = load(path)
        else:
            model = None
            if mode != "uniform":
                model, info = read(root / tag(mode, seed), device)
                if (info["seed"], info["mode"]) != (seed, mode):
                    raise ValueError("Incompatible sampling policy")
            bodies = {}
            for kind in BODIES:
                bodies[kind] = {
                    key: evaluate(model, kind, key, cfg, device)
                    for key in conditions(kind, model is not None)
                }
            packet = {
                "seed": seed,
                "mode": mode,
                "life": asdict(cfg),
                "bodies": bodies,
                "device": str(device),
                "torch": str(torch.__version__),
            }
            save(path, packet)
        rows.append(verify(packet, cfg, mode, seed))
        print(
            seed,
            mode,
            *[round(rows[-1]["bodies"][k]["usual"]["time"], 2) for k in BODIES],
            "s",
            round(monotonic() - start, 2),
            flush=True,
        )
    save(
        out / "summary.json",
        {
            "life": asdict(cfg),
            "seeds": seeds,
            "modes": modes,
            "records": rows,
            "summary": aggregates(rows),
        },
    )


def audit(out):
    meta = load(out / "summary.json")
    cfg = Life(**meta["life"])
    if any(len(meta[k]) != len(set(meta[k])) for k in ("modes", "seeds")):
        raise ValueError("Duplicate policy")
    rows = [
        verify(load(out / tag(mode, seed)), cfg, mode, seed)
        for seed, mode in sequence(meta["modes"], meta["seeds"])
    ]
    if meta["records"] != rows or meta["summary"] != aggregates(rows):
        raise ValueError("Test summary disagrees with the individual lives")
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/appraisal/policies"))
    p.add_argument("--out", type=Path, default=Path("runs/foraging"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--worlds", type=int, default=Life.worlds)
    p.add_argument("--steps", type=int, default=Life.steps)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        study(
            args.root,
            args.out,
            args.device,
            Life(worlds=args.worlds, steps=args.steps),
            seeds=args.seeds,
            modes=args.modes,
            resume=args.resume,
        )
    print("Verified", audit(args.out), "policy records.")
