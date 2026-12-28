"""An energy budget and birth mechanism shared by distinct habitats.

One stock unit is one energy unit. Bodies specify a requested intake and an
expenditure. The habitat resolves all competitors together. No task labels
or precomputed behavioral rewards are supplied to the controller.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from alife.core import (
    Births,
    Channels,
    Habitat,
    Initial,
    Outcome,
    Resolution,
    expand_to,
    select,
)


@dataclass(frozen=True)
class Budget:
    founder_energy: float = 0.5
    capacity: float = 1.0
    mature: int = 32
    lifespan: int = 350
    birth_at: float = 0.86
    transfer: float = 0.35
    reproduce: bool = True

    def __post_init__(self):
        if not (
            0 < self.founder_energy <= self.capacity
            and 0 < self.transfer < self.birth_at <= self.capacity
        ):
            raise ValueError("Invalid energy budget")
        if self.mature < 0 or self.lifespan < 1:
            raise ValueError("Invalid life history")


@dataclass(frozen=True)
class Assimilation:
    """Energy retained from the received mass, costs and additional local signals.

    Energy must be between zero and the amount received. Cost includes work
    and any internal damage. Report extra channels under fresh names.
    """

    gain: torch.Tensor
    cost: torch.Tensor
    body: Channels = field(default_factory=dict)
    events: Channels = field(default_factory=dict)


class ResourceWorld(Habitat):
    """Template for a stock that can be sampled, moved through and consumed."""

    def __init__(
        self, founders: dict[str, int], budget: Budget, *, regrowth: float = 0.04
    ):
        super().__init__()
        self.founders = founders
        self.budget = budget
        if not 0 <= regrowth <= 1:
            raise ValueError("Regrowth is a fraction of the missing stock")
        self.regrowth = regrowth

    def start(self, layouts, rng):
        if layouts.keys() != self.founders.keys():
            raise ValueError("Declare an initial count for each population")
        fields = self.initialize(next(iter(layouts.values())), rng.fork("resources"))
        groups = {
            k: self.place(v, self.founders[k], rng.fork("placements").fork(k))
            for k, v in layouts.items()
        }
        return Initial(fields, groups)

    def renewal_rate(self, fields):
        """Return a scalar or one growth fraction per world."""
        return self.regrowth

    def replenish(self, fields):
        stock = fields["stock"]
        rate = self.renewal_rate(fields)
        if torch.is_tensor(rate):
            rate = expand_to(rate, stock)
        return stock + rate * (fields["ceiling"] - stock).clamp_min(0.0)

    def assimilate(self, state, key, moved, amount, intent):
        return Assimilation(amount, intent["cost"])

    def forward(self, state, intents, rng):
        cfg = self.budget
        stock = self.replenish(state.fields)
        keys = sorted(state.groups)
        moved = {
            k: self.travel(state.fields, state.groups[k].body, intents[k]) for k in keys
        }
        requests = {k: intents[k]["demand"].clamp_min(0.0) for k in keys}
        remaining, receipts = self.distribute(stock, moved, requests, keys)
        results = {}
        for key in keys:
            pop = state.groups[key]
            amount = receipts[key]
            digestion = self.assimilate(state, key, moved[key], amount, intents[key])
            gain = digestion.gain
            expenditure = digestion.cost.clamp_min(0.0)
            available = pop.body["energy"] + gain
            energy = (available - expenditure).clamp(0.0, cfg.capacity)
            survives = (pop.age + 1 < cfg.lifespan) & (energy > 0) & pop.alive
            body = {
                **pop.body,
                **moved[key],
                **digestion.body,
                "energy": energy,
                "intake": gain,
            }
            births = None
            if cfg.reproduce:
                bid = survives & (pop.age + 1 >= cfg.mature) & (energy >= cfg.birth_at)
                placement = self.disperse(
                    state.fields, body, rng.fork("dispersal").fork(key)
                )
                placement["energy"] = torch.full_like(energy, cfg.transfer)
                births = Births(bid, placement, {"energy": energy - cfg.transfer})
            # Includes actual costs, overflow and the body stores lost on death.
            # The debit for an accepted birth is a transfer within this sum.
            loss = available - select(survives, energy) + (amount - gain)
            events = {
                **digestion.events,
                "received": amount,
                "spent": torch.minimum(expenditure, available),
                "lost": loss,
            }
            results[key] = Outcome(body, survives, births, events)
        return Resolution({**state.fields, "stock": remaining}, results)
