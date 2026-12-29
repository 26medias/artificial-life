"""Paired contests with inherited visual responses on three kinds of ground."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch

from alife.analysis import cohorts, lineages
from alife.analysis.measurements import decode, encode
from alife.core import Engine, Organism, gather
from alife.habitats import nursery as h
from alife.habitats.home_ground import GROUNDS, Ground
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable
from alife.neural.disposition import Disposition

OPPONENTS = ("zero", "marker", "identical")
COLUMNS = ("decisions", "births", "deaths", "meals", "injuries")
PAIRS = tuple(itertools.product(OPPONENTS, GROUNDS))
MAIN = "zero.home-reversed.share"


@dataclass(frozen=True)
class Founding:
    slots: torch.Tensor
    original: torch.Tensor
    marker: torch.Tensor
    spectra: torch.Tensor
    labels: torch.Tensor

    @property
    def occupied(self):
        return self.slots[:, 0] >= 0

    def build(self, brain, census, rival, ground, reverse, *, debug=False):
        other = {
            "zero": torch.zeros_like(self.original),
            "marker": self.marker,
            "identical": self.original,
        }[rival]
        genome = lineages.compete_pairs(
            {"connections": self.original},
            {"connections": other},
            slots=census.capacity,
            reverse=reverse,
        )
        habitat = Ground(census, self.spectra, self.labels, self.occupied, ground)
        eye = h.Eye(census.scene, census.law, "visible")
        residents = Organism(
            census.capacity, eye, Disposition(brain), h.v.Body(census.scene), genome
        )
        return Engine(habitat, {h.GROUP: residents}, debug=debug).to(
            next(brain.parameters()).device
        )


def sample(history, founders, seed):
    if type(founders) is not int or founders < 2 or founders % 2:
        raise ValueError("Use one founder on each side of every pair")
    live, genes = history.donors()
    worlds, capacity = live.shape
    valid = live.any(1)
    draws = torch.rand(
        worlds, founders // 2, generator=torch.Generator().manual_seed(seed)
    )
    ids = torch.arange(capacity).expand(worlds, -1)
    slots = torch.full(draws.shape, -1)
    if valid.any():
        slots[valid] = cohorts.sample(live[valid], ids[valid], draws[valid])

    def trait(name):
        return gather(genes[name], slots.clamp_min(0))

    return Founding(
        slots, trait("connections"), trait("marker"), history.spectra, history.labels
    )


def observer(census):
    def measure(before, step):
        old, new = before.groups[h.GROUP], step.state.groups[h.GROUP]
        row = step.records[h.GROUP]
        invalid = lineages.invalid_inheritance(old, new, row)
        invalid |= census.measure(before, step)[:, -1].bool()
        sides = lineages.members(old)
        events = torch.stack(
            (
                old.alive,
                row.reproduced,
                row.died,
                row.events["meals"],
                row.events["injuries"],
            ),
            -1,
        )
        counts = (sides.unsqueeze(-1) * events.unsqueeze(-2)).sum(1)
        command = torch.where(old.alive, row.actions["motor"] + 1, 0)
        return torch.cat((counts.flatten(1), invalid[:, None], command), -1)

    return measure


def prefix(counts):
    """Decisions up to and including the first interception anywhere in a world."""
    meals = counts[..., 3].sum(-1)
    return (meals.cumsum(0) == meals) & (counts[..., 0].sum(-1) > 0)


def pack(trace):
    width = 2 * len(COLUMNS)
    if trace[..., width].any():
        raise ValueError("Broken ancestry, contact or budget in a contest")
    counts = trace[..., :width].unflatten(-1, (2, len(COLUMNS)))
    return {
        "events": encode(counts),
        "prefix": encode(trace[..., width + 1 :][prefix(counts)]),
    }


@torch.inference_mode()
def run(brain, census, founders, seed, design, *, capture=0):
    # Only start() varies between placements and grounds. Traits, the material
    # catalog, and the occupancy mask all live in state after initialization.
    segment = None
    records = {}
    for rival, ground in PAIRS:
        pair = []
        for reverse in (False, True):
            sim = founders.build(brain, census, rival, ground, reverse)
            state = sim.start(design.worlds, seed=seed)
            if segment is None:
                requests = signature(sim, state)
                segment = Segment(sim, observer(census), capture=capture)
            trace = []
            while state.tick < design.ticks[-1]:
                draws = DrawTable(
                    design.block, state.device, (seed << 32) + state.tick, requests
                )
                state, events = segment(state, draws, design.block, offset=0)
                trace.append(events)
            pair.append(pack(torch.cat(trace).cpu()))
        records[rival + "." + ground] = pair
    return {"slots": founders.slots.tolist(), "pairs": records}


def unpack(data, founders, census, design):
    dims = (design.ticks[-1], design.worlds)
    if set(data) != {"events", "prefix"}:
        raise ValueError("Missing side events or command history")
    trace = decode(data["events"], torch.Size((*dims, 2, len(COLUMNS))))
    size, births, deaths, meals, injuries = trace.unbind(-1)
    current = size + births - deaths
    if (
        (size[0] != founders.occupied[:, None] * (census.founders // 2)).any()
        or (size[1:] != current[:-1]).any()
        or (current.sum(-1) > census.capacity).any()
        or (births + deaths > size).any()
        or births[: census.scene.life.mature - 1].any()
        or (injuries > meals).any()
        or (meals.sum(-1) > census.scene.surfaces).any()
        or ((meals > 0) & (size == 0)).any()
    ):
        raise ValueError("Invalid family sizes, births, deaths or meals")
    early = prefix(trace)
    if early.any():
        motor = decode(data["prefix"], torch.Size((int(early.sum()), census.capacity)))
        if (
            (motor > 9).any()
            or (motor[:, : census.founders] == 0).any()
            or motor[:, census.founders :].any()
        ):
            raise ValueError("Invalid motor command before first contact")
    elif data["prefix"] != "":
        raise ValueError("Commands without a living source")
    return trace


def summarize(data, founders, census, design):
    if (
        set(data) != {"slots", "pairs"}
        or data["slots"] != founders.slots.tolist()
        or data["pairs"].keys() != {r + "." + g for r, g in PAIRS}
    ):
        raise ValueError("Changed donors or missing tests")
    valid = founders.occupied
    out = {"occupied": [int(valid.sum())]}
    times = torch.tensor(design.ticks) - 1
    for rival in OPPONENTS:
        shares = {}
        for ground in GROUNDS:
            key = rival + "." + ground
            rows = data["pairs"][key]
            if len(rows) != 2:
                raise ValueError("Require both founding placements")
            traces = [unpack(x, founders, census, design) for x in rows]
            if rival == "identical" and (
                not torch.equal(traces[0], traces[1].flip(2))
                or rows[0]["prefix"] != rows[1]["prefix"]
            ):
                raise ValueError("An observer label altered the identical contest")
            if ground == "home":
                reference = traces
            if ground == "reversed":
                for a, b, u, v in zip(
                    reference, traces, data["pairs"][rival + ".home"], rows, strict=True
                ):
                    mask = prefix(a)
                    if (
                        not torch.equal(mask, prefix(b))
                        or not torch.equal(a[..., 3][mask], b[..., 3][mask])
                        or not torch.equal(
                            a[..., 4][mask] + b[..., 4][mask], a[..., 3][mask]
                        )
                        or u["prefix"] != v["prefix"]
                    ):
                        raise ValueError(
                            "Home and reversed diverged before a consequence"
                        )
            steps = torch.stack(traces)
            total = steps.cumsum(1)[:, times].double()
            counts = total[..., 0]
            fraction = counts[..., 0] / counts.sum(-1).clamp_min(1)
            shares[ground] = share = fraction.mean(0)
            out[key + ".conditional"] = (
                share[:, valid].mean(1).tolist() if valid.any() else None
            )
            out[key + ".excess"] = ((share - 0.5) * valid).mean(1).tolist()
            population = (steps[..., 0] + steps[..., 1] - steps[..., 2])[:, times]
            out[key + ".survival"] = (
                population.sum(-1).gt(0).double().mean((0, 2)).tolist()
            )
            for j, name in enumerate((*COLUMNS, "size")):
                values = population.double() if name == "size" else total[..., j]
                means = values.mean((0, 2))
                for side, group in enumerate(("original", "other")):
                    out[f"{key}.{group}.{name}"] = means[:, side].tolist()
        for a, b in itertools.combinations(GROUNDS, 2):
            out[f"{rival}.{a}-{b}.share"] = (shares[a] - shares[b]).mean(1).tolist()
    return out
