"""Filter assemblies that can absorb different amounts from the same flow."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from alife.core import Decision, Founders, Initial, Outcome, Resolution
from alife.habitats.inlets import Flow, Inlets, Valve


@dataclass(frozen=True)
class Yields:
    base: float = 0.05
    poor: float = 0.3
    regular: float = 1.6
    rich: float = 3.6

    def __post_init__(self):
        if (
            not all(math.isfinite(x) for x in vars(self).values())
            or not 0 <= self.poor < self.regular < self.rich
            or self.base <= 0
        ):
            raise ValueError("Use a positive base and ordered nonnegative yields")


class Assembly(Valve):
    """Engage one selective membrane at its preferred port."""

    def forward(self, observations, memory, genes, rng):
        d = super().forward(observations, memory, genes, rng)
        return Decision({**d.actions, "band": genes["band"]})


class Extraction(Inlets):
    """Each slot gets its own flow and a hidden interval of enhanced yield.

    The second yield state applies only to one random band, from the slot's
    opening age up to but excluding the closing age. Both start at zero.
    Set these two fields on a fresh state to specify an environment.
    """

    def __init__(self, yields=Yields(), *, ports=8, power=5):
        super().__init__(Flow(bands=2, ports=ports, power=power, hazard=0.0))
        self.yields = yields

    def start(self, layouts, rng):
        layout = layouts[self.name]
        fields = {
            "concentration": self.influx(layout, rng.fork("fluid")),
            "alternative": (rng.fork("band").uniform(*layout.shape) < 0.5).long(),
            "opening": layout.zeros(dtype=torch.long),
            "closing": layout.zeros(dtype=torch.long),
        }
        return Initial(
            fields, {self.name: Founders(layout.founders(), {"intake": layout.zeros()})}
        )

    def forward(self, state, intents, rng):
        f = state.fields
        group = state.groups[self.name]
        action = intents[self.name]
        selected, port = action["band"], action["open"]
        image = f["concentration"]
        where = 2 * port + selected
        amount = image.flatten(-2).gather(-1, where[..., None]).squeeze(-1)
        rich = (group.age >= f["opening"]) & (group.age < f["closing"])
        alternative = selected == f["alternative"]
        y = self.yields
        rate = torch.where(rich, y.rich, y.poor).to(amount.dtype)
        intake = y.base + torch.where(alternative, rate, y.regular) * amount
        return Resolution(
            {
                **f,
                "concentration": self.influx(
                    group.layout(image.dtype), rng.fork("fluid")
                ),
            },
            {
                self.name: Outcome(
                    {"intake": intake},
                    group.alive,
                    events={
                        "received": intake,
                        "amount": amount,
                        "alternative": alternative,
                        "rich": rich,
                    },
                )
            },
        )
