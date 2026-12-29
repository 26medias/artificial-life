"""Follow optical connections through a shared population and rebuild each donor."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.analysis.measurements import decode, encode
from alife.analysis.nursery import COLUMNS, Census
from alife.analysis.pedigree import Pedigree, events
from alife.core import select
from alife.habitats.nursery import GROUP
from alife.learning.segments import trace_blocks
from alife.neural.disposition import TRAITS

WIDTH = 36


def weights(pop):
    return torch.cat([pop.genes[k].flatten(2) for k in TRAITS], -1)


def observer(census: Census):
    """One fixed-size result per world, suitable for captured population steps."""

    def sample(before, step):
        old, after = before.groups[GROUP], step.state.groups[GROUP]
        row = step.records[GROUP]
        counts = census.measure(before, step)
        energy, tissue = row.events["after"].unbind(-1)
        cause = torch.where(energy == 0, 1, torch.where(tissue == 0, 2, 3))
        code = events(old, after, row, cause * row.died)
        links = weights(after)
        survivor = old.alive & ~row.died
        invalid = survivor & (links != weights(old)).any(-1)
        for v in after.memory.values():
            invalid |= row.newborn & v.reshape(*invalid.shape, -1).ne(0).any(-1)
        code = code.masked_fill(invalid, -1)
        return torch.cat((counts, code, links.flatten(1)), -1)

    return sample


def catalog(start):
    pop = start.groups[GROUP]
    # Test labels are unused during evolution when effects are randomized.
    return {
        "spectra": start.fields["spectra"].tolist(),
        "labels": start.fields["effects"].tolist(),
        "coating": pop.body["material"][:, 0].tolist(),
        "positions": pop.body["position"].tolist(),
    }


def check_catalog(data, census, worlds):
    cfg = census.scene
    light, label = torch.tensor(data["spectra"]), torch.tensor(data["labels"])
    material = torch.tensor(data["coating"])
    positions = torch.tensor(data["positions"])
    if (
        set(data) != {"spectra", "labels", "coating", "positions"}
        or label.dtype != torch.bool
        or label.shape != (worlds, cfg.materials)
        or (label.sum(1) != cfg.materials // 2).any()
        or light.shape != (worlds, cfg.materials, cfg.channels)
        or material.shape != (worlds, cfg.channels)
        or any(
            v.dtype != torch.float32
            or not v.isfinite().all()
            or (v.norm(dim=-1) - 1).abs().max() > 1e-5
            for v in (light, material)
        )
        or positions.shape != (worlds, census.capacity, 2)
        or not ((positions >= 0) & (positions < cfg.side)).all()
        or positions[:, census.founders :].any()
    ):
        raise ValueError("Changed catalog, material labels or population geometry")


@dataclass(frozen=True)
class History:
    tree: Pedigree
    genes: torch.Tensor
    spectra: torch.Tensor
    labels: torch.Tensor
    census: dict

    def donors(self, tick=None):
        """One matrix per set of connections and living donor. Mask unused slots."""
        tree = self.tree
        rows = tree.living(tree.shape[0] if tick is None else tick)
        alive = rows >= 0
        values = self.genes[rows.clamp_min(0)]
        links = select(alive, values).unflatten(-1, (2, 3, 6))
        return alive, dict(zip(TRAITS, links.unbind(-3), strict=True))

    def check(self, snapshots):
        for tick, (uid, age, generation, links) in snapshots.items():
            rows = self.tree.living(tick)
            alive = rows.ge(0)
            ids = rows[alive]
            if (
                not torch.equal(alive, uid.ge(0))
                or not torch.equal(self.tree.uid[ids], uid[alive])
                or not torch.equal(tick - self.tree.birth[ids], age[alive])
                or not torch.equal(generation[alive], self.tree.generation[ids])
                or not torch.equal(self.genes[ids], links[alive])
            ):
                raise ValueError("Recorded pedigree differs from the simulation")

    def summary(self, ticks):
        size = self.census["size"]
        out = {k: v.double().mean(1) for k, v in self.census.items()}
        out["occupied"] = size.gt(0).double().mean(1)
        depth, families = [], []
        for tick in ticks:
            indices = self.tree.living(tick)
            alive = indices >= 0
            members = indices[alive]
            depth.append(
                self.tree.generation[members].double().sum() / indices.shape[0]
            )
            families.append(
                self.tree.founder[members].unique().numel() / indices.shape[0]
            )
        out["families"] = torch.tensor(families, dtype=torch.float64)
        out["generation_sum_per_world"] = torch.stack(depth)
        return out


def inspect(raw, census, design):
    if set(raw) != {"catalog", "census", "events", "genes"}:
        raise ValueError("Incomplete population archive")
    check_catalog(raw["catalog"], census, design.worlds)
    x = census.inspect(raw["census"], design.ticks, design.worlds)
    events = decode(
        raw["events"], torch.Size((design.ticks[-1], design.worlds, design.capacity))
    )
    start = (torch.arange(design.capacity) < design.founders).expand(design.worlds, -1)
    tree = Pedigree.reconstruct(start, events)
    life = census.scene.life
    child = tree.parent >= 0
    parent = tree.parent[child]
    birth, death, cause = tree.birth, tree.death, tree.cause
    age = torch.where(death < 0, design.ticks[-1], death) - birth
    if (
        (cause > 3).any()
        or (age > life.lifespan).any()
        or ((age >= life.lifespan) & (death < 0)).any()
        or ((cause == 3) & (age != life.lifespan)).any()
        or (birth[child] - birth[parent] < life.mature).any()
        or ((death[parent] >= 0) & (death[parent] <= birth[child])).any()
    ):
        raise ValueError("Invalid lifetime, cause of death or parent")
    for i, tick in enumerate(design.ticks):
        died = (death >= 0) & (death <= tick)
        counts = {
            "decisions": torch.minimum(age, (tick - birth).clamp_min(0)),
            "births": child & (birth <= tick),
            "starved": died & (cause == 1),
            "injured": died & (cause == 2),
            "aged": died & (cause == 3),
        }
        for key, v in counts.items():
            total = torch.zeros(design.worlds, dtype=torch.long)
            total.scatter_add_(0, tree.world, v.long())
            if not torch.equal(total, x[key][i]):
                raise ValueError("Pedigree and population counts disagree")
    genes = tree.inherit(raw["genes"], WIDTH)
    if genes[~child].any() or (genes.abs() > 1.5).any():
        raise ValueError("Nonzero founder or invalid inherited weight")
    return History(
        tree,
        genes,
        torch.tensor(raw["catalog"]["spectra"]),
        torch.tensor(raw["catalog"]["labels"]),
        x,
    )


@torch.inference_mode()
def follow(sim, seed, design, census, *, capture=0):
    initial = sim.start(design.worlds, seed=seed)
    start = initial.groups[GROUP]
    setup = catalog(initial)
    population = start.alive.cpu()
    labels = [weights(start).cpu()[population]]
    snapshots, codes, rows = {}, [], []
    totals = None
    for state, trace in trace_blocks(
        sim,
        initial,
        design.ticks[-1],
        observer(census),
        block=design.block,
        capture=capture,
    ):
        size = len(COLUMNS) - 1
        counts, changes, values = trace.cpu().split(
            (size, design.capacity, design.capacity * WIDTH), -1
        )
        if (changes < 0).any() or (changes > 255).any():
            raise ValueError(
                "Changed adult weights, inherited memory or invalid parent"
            )
        codes.append(changes.long())
        births = changes.remainder(design.capacity + 1).ne(0)
        labels.append(values.unflatten(-1, (design.capacity, WIDTH))[births])
        part = counts.sum(0, dtype=torch.float64)
        totals = part if totals is None else totals + part
        if state.tick in design.ticks:
            pop = state.groups[GROUP]
            rows.append(census.snapshot(state, totals.to(state.device)).cpu())
            snapshots[state.tick] = tuple(
                v.cpu() for v in (pop.uid, pop.age, pop.generation, weights(pop))
            )
    record = torch.cat(codes)
    tree = Pedigree.reconstruct(population, record)
    raw = {
        "catalog": setup,
        "census": census.pack(rows),
        "events": encode(record),
        "genes": tree.changes(torch.cat(labels)),
    }
    history = inspect(raw, census, design)
    history.check(snapshots)
    return raw, history
