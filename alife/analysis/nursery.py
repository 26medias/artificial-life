"""Check one shared population during a run and audit the saved census."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.habitats import nursery as h
from alife.habitats.commons import Commons
from alife.habitats.risk import ContactLaw

COUNTS = ("decisions", "births", "starved", "injured", "aged", "meals", "damaging")
COLUMNS = ("size", "energy", *COUNTS, "overflow", "lost")


@dataclass(frozen=True)
class Census:
    scene: Commons
    law: ContactLaw
    founders: int
    capacity: int

    def __post_init__(self):
        if self.law.stores.maintenance != 1 or not 0 < self.founders <= self.capacity:
            raise ValueError("Use unit maintenance and a nonempty founding population")

    def measure(self, before, step):
        """Verify exclusive contacts, reserve changes, aging and actual payments."""
        life = self.scene.life
        old, row = before.groups[h.GROUP], step.records[h.GROUP]
        new = step.state.groups[h.GROUP]
        stores = self.law.stores
        energy, integrity = old.body["reserves"].unbind(-1)
        touched = row.events["contact"]
        used = touched.any(1)
        injuries = (touched & ~before.fields["positive"][:, None]).sum(-1)
        meals = touched.sum(-1)
        fuel = energy + meals * self.law.food - old.alive.long()
        tissue = (
            integrity + old.alive.long() * stores.repair - injuries * self.law.damage
        )
        overflow = (fuel - stores.capacity).clamp_min(0)
        fuel = fuel - overflow
        tissue = tissue.clamp(0, stores.strength)
        empty = old.alive & (fuel == 0)
        hurt = old.alive & (tissue == 0)
        aged = old.alive & ~(empty | hurt) & (old.age + 1 >= life.lifespan)
        died = empty | hurt | aged
        survive = old.alive & ~died
        bids = survive & (old.age + 1 >= life.mature) & (fuel >= life.birth_at)
        paid = row.reproduced
        births = row.newborn.sum(1)
        expected = torch.minimum(bids.sum(1), self.capacity - survive.sum(1))
        if not life.reproduce:
            expected = torch.zeros_like(expected)
        after, health = new.body["reserves"].unbind(-1)
        invalid = (
            (births != paid.sum(1))
            | (births != expected)
            | (new.size != old.size - died.sum(1) + births)
            | (new.next_id != old.next_id + births)
            | (row.died != died).any(1)
            | (paid & ~bids).any(1)
            | (survive & (old.uid != new.uid)).any(1)
            | (row.newborn & (new.age != 0)).any(1)
            | (row.newborn & new.memory["occupied"].any(-1)).any(1)
            | (used & ~before.fields["surfaces.active"]).any(1)
            | (used & step.state.fields["surfaces.active"]).any(1)
            | (used.sum(1) != meals.sum(1))
            | (injuries != row.events["injuries"]).any(1)
            | (meals != row.events["meals"]).any(1)
            | (
                after
                != fuel * survive + (row.newborn.long() - paid.long()) * life.transfer
            ).any(1)
            | (health != tissue * survive + row.newborn * stores.strength).any(1)
        )
        return torch.stack(
            (
                old.size,
                births,
                empty.sum(1),
                hurt.sum(1),
                aged.sum(1),
                meals.sum(1),
                injuries.sum(1),
                overflow.sum(1),
                (fuel * died).sum(1),
                invalid.long(),
            ),
            -1,
        )

    def snapshot(self, state, totals):
        pop = state.groups[h.GROUP]
        energy = pop.body["reserves"][..., 0].sum(1)
        return torch.cat((pop.size[:, None], energy[:, None], totals), -1)

    def pack(self, rows):
        data = torch.stack(rows).cpu()
        if data[..., -1].any() or not torch.equal(data, data.round()):
            raise ValueError("Invalid contact, stores or allocation of offspring")
        return dict(
            zip(COLUMNS, data[..., :-1].long().movedim(-1, 0).tolist(), strict=True)
        )

    def inspect(self, archive, ticks, worlds):
        if set(archive) != set(COLUMNS):
            raise ValueError("Incomplete census")
        x = {k: torch.tensor(archive[k]) for k in COLUMNS}
        duration = torch.tensor((0, *ticks)).diff()[:, None]
        if (duration <= 0).any() or any(
            t.dtype != torch.long
            or t.shape != (len(ticks), worlds)
            or (t < 0).any()
            or (t > 2**40).any()
            for t in x.values()
        ):
            raise ValueError(
                "Use increasing times and complete nonnegative integer counts"
            )

        def delta(t):
            return t.diff(dim=0, prepend=torch.zeros_like(t[:1]))

        n, made, fuel, steps = (x[k] for k in ("size", "births", "energy", "decisions"))
        lost = x["starved"] + x["injured"] + x["aged"]
        extinct = n[:-1] == 0
        if (
            (n > self.capacity).any()
            or (fuel < n).any()
            or (fuel > n * self.law.stores.capacity).any()
            or (delta(steps) > duration * self.capacity).any()
            or (
                delta(steps)
                < torch.cat((n[:1].new_full((1, worlds), self.founders), n[:-1]))
            ).any()
            or (delta(made + lost) > delta(steps)).any()
            or (delta(x["meals"]) > duration * self.scene.surfaces).any()
            or (delta(x["damaging"]) > delta(x["meals"])).any()
            or (delta(x["injured"]) > delta(x["damaging"])).any()
            or any(
                (delta(x[k]) < 0).any() or x[k].diff(dim=0)[extinct].any()
                for k in COLUMNS[2:]
            )
            or (n != self.founders + made - lost).any()
            or (
                fuel
                != self.founders * self.scene.life.founder_energy
                + x["meals"] * self.law.food
                - steps
                - x["overflow"]
                - x["lost"]
            ).any()
        ):
            raise ValueError("Population or energy ledger disagrees")
        return x
