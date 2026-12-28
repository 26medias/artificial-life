"""Record evolving populations, retaining the last occupancy even after extinction."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.analysis.demography import contributions
from alife.core import gather


def cyclic_groups(traits):
    """Balance the same donors across mixed and uniform groups.

    Input axes are world, donor, then the shape of one donor's traits.
    Output axes are world, trial, slot, then trait axes. Both assignments
    put each donor into each slot once. Start with a full group of donors.
    """
    if traits.ndim < 2 or min(traits.shape[:2]) < 1:
        raise ValueError("Need at least one world and one donor")
    n = traits.shape[1]
    index = torch.arange(n, device=traits.device)
    mixed = traits[:, (index[:, None] + index) % n]
    uniform = traits[:, index[:, None].expand(n, n)]
    return mixed, uniform


def values(pop, loci):
    """Stack scalar genes for simultaneous measurement. Inactive slots are zero."""
    v = torch.stack([pop.genes[k] for k in loci], -1)
    if v.ndim != 3:
        raise ValueError("Supply scalar inherited traits")
    return v


def decompose(before, after, record, loci):
    old = values(before, loci).double()
    new = values(after, loci).double()
    parts = contributions(before, after, record, old, new)
    return torch.stack([parts[k] for k in ("birth", "death", "transmission")], -1)


@torch.inference_mode()
def follow(sim, group, loci, *, worlds, seed, ticks, interval, observe=None):
    """Follow a closed population of scalar-trait carriers in independent worlds.

    An optional observer receives the pre-step population, its decision record
    and the new population. It should treat all three as read-only.
    """
    if min(worlds, ticks, interval) < 1 or not loci or len(set(loci)) != len(loci):
        raise ValueError("Specify a positive horizon and distinct traits")
    state = sim.start(worlds, seed=seed)
    pop = state.groups[group]
    genes = values(pop, loci)
    last = pop.alive
    if not last.any(1).all():
        raise ValueError("Need an occupied initial population in every world")
    date = torch.zeros(worlds, dtype=torch.long, device=state.device)
    change = torch.zeros(worlds, len(loci), 3, dtype=torch.float64, device=state.device)
    births = torch.zeros_like(date)
    deaths = torch.zeros_like(date)

    def row():
        return {
            "tick": state.tick,
            "size": pop.size.tolist(),
            "births": births.tolist(),
            "deaths": deaths.tolist(),
            "generation": pop.generation.sum(1).tolist(),
            "traits": values(pop, loci).double().sum(1).tolist(),
        }

    history = [row()]
    for tick in range(1, ticks + 1):
        step = sim(state)
        state = step.state
        record = step.records[group]
        prior, pop = pop, state.groups[group]
        if observe is not None:
            observe(prior, record, pop)
        change += decompose(prior, pop, record, loci)
        births += record.reproduced.sum(1)
        deaths += record.died.sum(1)
        occupied = pop.alive.any(1)
        date = torch.where(occupied, tick, date)
        last = torch.where(occupied[:, None], pop.alive, last)
        genes = torch.where(occupied[:, None, None], values(pop, loci), genes)
        if tick % interval == 0 or tick == ticks:
            history.append(row())
    return {
        "history": history,
        "last": {
            "tick": date.tolist(),
            "alive": last.tolist(),
            "values": genes.tolist(),
        },
        "change": change.tolist(),
    }


def recover(data, *, worlds, slots, ticks, low, high):
    """Check the shape and support of the last cohort in each world."""
    archive = data["last"]
    day = torch.tensor(archive["tick"])
    live = torch.tensor(archive["alive"])
    genes = torch.tensor(archive["values"], dtype=torch.float64)
    if (
        day.shape != (worlds,)
        or day.dtype != torch.long
        or day.min() < 0
        or day.max() > ticks
        or live.dtype != torch.bool
        or live.shape != (worlds, slots)
        or not live.any(1).all()
        or genes.shape != (worlds, slots, len(low))
        or len(high) != len(low)
        or not genes.isfinite().all()
        or (genes[live] < genes.new_tensor(low)).any()
        or (genes[live] > genes.new_tensor(high)).any()
        or genes[~live].any()
    ):
        raise ValueError("Invalid last occupied cohort")
    return day, live, genes


def sample(live, genes, draws):
    """Select occupied slots uniformly with replacement using supplied quantiles."""
    if (
        live.ndim != 2
        or live.dtype != torch.bool
        or genes.shape[:2] != live.shape
        or draws.ndim != 2
        or draws.shape[0] != live.shape[0]
        or not live.any(1).all()
        or not ((draws >= 0) & (draws < 1)).all()
    ):
        raise ValueError("Incompatible cohort or quantiles")
    rank = (draws.double() * live.sum(-1, keepdim=True)).long()
    index = (rank[..., None] >= live.long().cumsum(-1)[:, None, :]).sum(-1)
    return gather(genes, index)


@dataclass(frozen=True)
class Census:
    """All arrays have one row per world. A last occupied mean always exists."""

    size: torch.Tensor
    births: torch.Tensor
    deaths: torch.Tensor
    generation: torch.Tensor
    day: torch.Tensor
    live: torch.Tensor
    genes: torch.Tensor
    change: torch.Tensor
    ticks: int

    @property
    def average(self):
        return self.genes.sum(1) / self.live.sum(1)[:, None]

    @property
    def survived(self):
        return self.day == self.ticks

    def summary(self, loci):
        def mean(x):
            return float(x.double().mean())

        avg = self.average
        ok = self.survived
        if len(loci) != avg.shape[-1]:
            raise ValueError("Expected one name per locus")
        result = {
            "survival": mean(ok),
            "time": mean((self.day + 1).clamp_max(self.ticks)),
            "count": mean(self.size),
            "archive_tick": mean(self.day),
            "archive_size": mean(self.live.sum(1)),
            "births": mean(self.births),
            "deaths": mean(self.deaths),
            "generation": float(self.generation.sum().double() / self.size.sum())
            if ok.any()
            else None,
            "components": self.change.mean(0).tolist(),
        }
        for i, key in enumerate(loci):
            result[key] = mean(avg[:, i])
            result["living_" + key] = mean(avg[ok, i]) if ok.any() else None
        return result


def verify(data, *, worlds, slots, ticks, interval, low, high, initial):
    """Audit census identities for a closed population starting at capacity.

    Supply the sum of each founder trait per world in double precision.
    The input can be a single common row or a different row per world.
    """
    day, live, genes = recover(
        data, worlds=worlds, slots=slots, ticks=ticks, low=low, high=high
    )
    rows = data["history"]
    times = list(range(0, ticks, interval)) + [ticks]
    if [r["tick"] for r in rows] != times:
        raise ValueError("Incomplete history")
    width = len(low)
    initial = torch.as_tensor(initial, dtype=torch.float64)
    if initial.shape not in ((width,), (worlds, width)):
        raise ValueError("Expected founder totals by trait")
    prior = torch.zeros(2, worlds, dtype=torch.long)
    for tick, row in zip(times, rows, strict=True):
        counts = torch.tensor(
            [row[k] for k in ("size", "generation", "births", "deaths")]
        )
        if (
            counts.dtype != torch.long
            or counts.shape != (4, worlds)
            or counts.min() < 0
        ):
            raise ValueError("Invalid demographic count")
        n, g, b, d = counts
        v = torch.tensor(row["traits"], dtype=torch.float64)
        if (
            v.shape != (worlds, width)
            or not v.isfinite().all()
            or (v < v.new_tensor(low) * n[:, None]).any()
            or (v > v.new_tensor(high) * n[:, None]).any()
            or (b < prior[0]).any()
            or (d < prior[1]).any()
            or (b > tick * slots).any()
            or (d > tick * slots).any()
            or (g > tick * n).any()
            or (n > slots).any()
            or not n.eq(slots + b - d).all()
            or not torch.equal(n > 0, day >= tick)
        ):
            raise ValueError("Census, extinction time or gene totals disagree")
        if tick == 0 and (b.any() or d.any() or not v.eq(initial).all()):
            raise ValueError("Wrong founder distribution")
        mask = day == tick
        if not torch.equal(n[mask], live[mask].sum(1)) or not torch.equal(
            v[mask], genes[mask].sum(1)
        ):
            raise ValueError("Last cohort differs from census")
        prior = counts[2:]
    change = torch.tensor(data["change"], dtype=torch.float64)
    result = Census(n, b, d, g, day, live, genes, change, ticks)
    if change.shape != (worlds, width, 3) or not torch.allclose(
        result.average, initial / slots + change.sum(-1), atol=1e-8, rtol=0
    ):
        raise ValueError(
            "Birth, mortality and transmission terms do not explain change"
        )
    return result
