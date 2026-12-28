"""A stationary filter feeder in a changing flow of mixed solutes."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from alife.core import (
    Controller,
    Decision,
    Engine,
    Founders,
    Genome,
    Habitat,
    Initial,
    Organism,
    Outcome,
    Resolution,
    Sensor,
)
from alife.neural.repertoire import Repertoire


@dataclass(frozen=True)
class Flow:
    bands: int = 3
    ports: int = 8
    hazard: float = 0.04
    power: int = 5

    def __post_init__(self):
        if (
            any(type(n) is not int for n in (self.bands, self.ports, self.power))
            or min(self.bands, self.ports) < 2
            or self.power < 1
            or not 0 <= self.hazard <= 1
        ):
            raise ValueError("Use multiple ports and bands, with valid flow parameters")


class Inlets(Habitat):
    """An open flow replaces all solutes between intakes.

    Every port admits the same background, plus an amount proportional to
    the concentration in one currently metabolizable band. The body sees
    the local concentrations but has no receptor for which band it can use.
    """

    name = "filter"

    def __init__(self, cfg=Flow()):
        super().__init__()
        self.cfg = cfg

    def influx(self, layout, rng):
        return rng.uniform(
            *layout.shape, self.cfg.ports, self.cfg.bands, dtype=layout.dtype
        ).pow(self.cfg.power)

    def start(self, layouts, rng):
        layout = layouts[self.name]
        if layout.slots != 1:
            raise ValueError("Use one stationary body per flow")

        def amount(key):
            return rng.fork(key).uniform(*layout.shape, dtype=layout.dtype)

        fields = {
            "concentration": self.influx(layout, rng.fork("fluid")),
            "usable": (amount("band") * self.cfg.bands).long(),
            "base": 0.05 + amount("base"),
            "coefficient": 0.6 + 2.8 * amount("coefficient"),
        }
        return Initial(
            fields, {self.name: Founders(layout.founders(), {"intake": layout.zeros()})}
        )

    def forward(self, state, intents, rng):
        f = state.fields
        group = state.groups[self.name]
        port = intents[self.name]["open"]
        image = f["concentration"]
        reading = image.gather(
            -2, port[..., None, None].expand(*port.shape, 1, self.cfg.bands)
        ).squeeze(-2)
        useful = reading.gather(-1, f["usable"][..., None]).squeeze(-1)
        intake = f["base"] + f["coefficient"] * useful

        def amount(key):
            return rng.fork(key).uniform(*port.shape, dtype=reading.dtype)

        switch = amount("change") < self.cfg.hazard
        delta = 1 + (amount("offset") * (self.cfg.bands - 1)).long()
        updated = (f["usable"] + delta * switch).remainder(self.cfg.bands)
        return Resolution(
            {
                **f,
                "usable": updated,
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
                        "change": switch,
                        "absorbed": reading,
                    },
                )
            },
        )


class Taps(Sensor):
    def forward(self, state, group, rng):
        return {
            "sample": state.fields["concentration"],
            "intake": state.groups[group].body["intake"],
        }


class Filters(Genome):
    """Each fixed motor opens the port with the largest reading in one band."""

    def __init__(self, bands):
        super().__init__()
        self.register_buffer("bands", torch.arange(bands))

    def founders(self, layout, rng):
        return {"band": self.bands.expand(*layout.shape, -1)}


class Valve(Controller):
    def forward(self, observations, memory, genes, rng):
        image = observations["sample"]
        band = genes["band"][..., None, None].expand(*image.shape[:-1], 1)
        port = image.gather(-1, band).squeeze(-1).argmax(-1)
        return Decision({"open": port})


def rooted(selector, cfg=Flow()):
    world = Inlets(cfg)
    brain = Repertoire(Valve(), cfg.bands, "intake", selector=selector)
    group = Organism(1, Taps(), brain, genome=Filters(cfg.bands))
    return Engine(world, {world.name: group})
