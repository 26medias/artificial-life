"""Find conditions for sustained local births, without scoring movement."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.core import Genome, Trait
from alife.experiments import mixed_travel as m
from alife.experiments.archive import load, save
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable

p, s, GROUP = m.p, m.s, m.e.GROUP
OUT = Path("runs/turnover/calibration")
PILOT = s.Design(worlds=64, seed=183001, schedule=(128, 256, 512, 1024, 2048))
COSTS = (0.045, 0.036, 0.030, 0.024, 0.018, 0.012)
BLOCK = 32
SYNAPSES = Trait(
    0.0, spread=0.55, mutation=0.18, low=-4.0, high=4.0, shape=(50,), probability=0.02
)


class Steering(Genome):
    """A different network in every founder. Family marks are census data."""

    def __init__(self, inheritance="mutable", *, sighted=True):
        if (
            inheritance not in ("mutable", "standing", "redraw")
            or type(sighted) is not bool
        ):
            raise ValueError("Unknown inheritance or receptor setting")
        super().__init__(steering=SYNAPSES)
        self.inheritance = inheritance
        self.sighted = sighted

    def founders(self, layout, rng):
        return {
            **super().founders(layout, rng),
            "family": torch.arange(layout.slots, device=layout.device).expand(
                layout.shape
            ),
            "sighted": layout.full(self.sighted, dtype=torch.bool),
        }

    def inherit(self, parents, rng):
        if self.inheritance == "standing":
            return dict(parents)
        if self.inheritance == "redraw":
            w = parents["steering"]
            trait = self.traits["steering"]
            z = rng.fork("steering").normal(*w.shape, dtype=w.dtype)
            return {
                **parents,
                "steering": (trait.mean + trait.spread * z).clamp(
                    trait.low, trait.high
                ),
            }
        return {**parents, **super().inherit(parents, rng)}


def rollout(sim, state, schedule, measure, *, block=BLOCK, capture=0):
    """Keep individual histories continuous, renewing only the table of draws."""
    if (
        not schedule
        or schedule[0] <= state.tick
        or tuple(sorted(set(schedule))) != tuple(schedule)
        or block < 1
        or any((t - state.tick) % block for t in schedule)
        or capture
        and block % capture
    ):
        raise ValueError(
            "Align increasing checkpoints, random blocks and capture length"
        )
    requests = signature(sim, state)
    segment = Segment(sim, measure, capture=capture)
    totals = None
    while state.tick < schedule[-1]:
        draws = DrawTable(
            block, state.device, (state.seed << 32) + state.tick, requests
        )
        state, trace = segment(state, draws, block, offset=0)
        part = trace.sum(0, dtype=torch.float64)
        totals = part if totals is None else totals + part
        if state.tick in schedule:
            yield state, totals


def events(before, step):
    pop = before.groups[GROUP]
    after = step.state.groups[GROUP]
    record = step.records[GROUP]
    births = record.newborn.sum(1)
    deaths = record.died.sum(1)
    invalid = (
        (births != record.reproduced.sum(1))
        | (after.size != pop.size + births - deaths)
        | ((pop.size == 0) & (after.size != 0))
    )
    return torch.stack([births, deaths, invalid.long()], -1)


@torch.inference_mode()
def calibration(sim, design=PILOT, *, block=BLOCK, capture=0):
    start = sim.start(design.worlds, seed=design.seed)
    rows = []
    for state, totals in rollout(
        sim, start, design.schedule, events, block=block, capture=capture
    ):
        rows.append(torch.cat([state.groups[GROUP].size[:, None], totals], -1))
    data = torch.stack(rows).long()
    if data[..., 3].any():
        raise ValueError("Inconsistent births, deaths or revival")
    return {"size": data[..., 0].tolist(), "births": data[..., 1].tolist()}


def inspect(data, design=PILOT, life=s.LIFE):
    measures = {k: torch.tensor(v, dtype=torch.float64) for k, v in data.items()}
    if set(measures) != {"size", "births"} or any(
        v.shape != (len(design.schedule), design.worlds)
        or not v.isfinite().all()
        or (v < 0).any()
        or (v != v.round()).any()
        for v in measures.values()
    ):
        raise ValueError("Expected nonnegative integer counts in every world")
    n, births = measures["size"], measures["births"]
    deaths = life.founders + births - n
    steps = torch.tensor((0, *design.schedule)).diff()[:, None]
    delta = births.diff(dim=0, prepend=torch.zeros_like(births[:1]))
    if (
        (n > life.capacity).any()
        or (delta < 0).any()
        or (delta > life.capacity * steps).any()
        or (deaths < 0).any()
        or (deaths.diff(dim=0) < 0).any()
        or ((n[:-1] == 0) & ((delta[1:] != 0) | (n[1:] != 0))).any()
    ):
        raise ValueError("Inconsistent population, offspring or loss counts")
    return {
        "occupied": n.gt(0).double().mean(1).tolist(),
        "mean_size": n.mean(1).tolist(),
        "mean_births": births.mean(1).tolist(),
        "median_births": torch.quantile(
            births, 0.5, dim=1, interpolation="midpoint"
        ).tolist(),
    }


def choose(rows, life=s.LIFE):
    return max(
        (
            cost
            for cost, row in rows.items()
            if row["occupied"][-1] >= 0.5
            and row["median_births"][-1] >= 4 * life.founders
        ),
        default=None,
    )


def settings(hunter, design, life, ground, block):
    return {
        "design": {**asdict(design), "schedule": list(design.schedule)},
        "life": asdict(life),
        "arena": asdict(replace(p.ARENA, count=life.capacity)),
        "ground": asdict(ground),
        "cover": asdict(p.g.LAYER),
        "hunter": hunter.tolist(),
        "steering": {**asdict(SYNAPSES), "shape": list(SYNAPSES.shape)},
        "block": block,
    }


def study(
    out=OUT,
    *,
    source=p.SOURCE,
    design=PILOT,
    life=s.LIFE,
    block=BLOCK,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
):
    if sum((resume, audit, reproduce)) > 1:
        raise ValueError("Choose one study mode")
    hunter = p.opponent(p.SEEDS[0], source)
    rows = {}
    for cost in COSTS:
        started = monotonic()
        ground = replace(p.g.GROUND, cost=cost)
        meta = settings(hunter, design, life, ground, block)
        path = out / f"cost-{cost:.3f}.json"
        read = audit or reproduce or (resume and path.exists())
        if read:
            record = load(path)
            if record["settings"] != meta:
                raise ValueError("Calibration settings changed")
            data = record["results"]
        if not read or reproduce:
            sim = m.population(
                Steering(), hunter, "lethal", device=device, life=life, ground=ground
            )
            measured = calibration(sim, design, block=block, capture=capture)
            if reproduce and data != measured:
                raise ValueError("Calibration did not reproduce")
            data = measured
        rows[cost] = inspect(data, design, life)
        if not read:
            save(
                path,
                {
                    "settings": meta,
                    "results": data,
                    "device": str(device),
                    "torch": str(torch.__version__),
                },
            )
        print(
            cost,
            "occupied",
            rows[cost]["occupied"][-1],
            "median births",
            rows[cost]["median_births"][-1],
            "seconds",
            round(monotonic() - started, 1),
            flush=True,
        )
    result = {
        "ticks": list(design.schedule),
        "costs": {str(k): v for k, v in rows.items()},
        "chosen": choose(rows, life),
    }
    path = out / "summary.json"
    if audit or reproduce:
        if load(path) != result:
            raise ValueError("Changed rule or calibration summary")
    else:
        save(path, result)
    print("chosen", result["chosen"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=p.SOURCE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    for key in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + key, action="store_true")
    study(**vars(parser.parse_args()))
