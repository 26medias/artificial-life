"""One hand-written policy, four bodies, two world topologies, no renderer."""

from __future__ import annotations

import argparse
import json

import torch

from alife.core import (
    Controller,
    Decision,
    Engine,
    Genome,
    Organism,
    SensorArray,
    Trait,
)
from alife.habitats import (
    Anchor,
    Hopper,
    Landscape,
    Network,
    PortReceptors,
    Rotor,
    Thruster,
    links,
)
from alife.spatial import Box, Grid, circle, sphere
from alife.spatial.sensors import Internal, Receptors


class LocalResponse(Controller):
    """A designed baseline. Only the port axis and the private energy store matter."""

    def forward(self, observations, memory, genes, rng):
        samples = observations["local.samples"].squeeze(-1)
        energy = observations["internal.energy"]
        response = (samples - samples.mean(-1, keepdim=True)).mul(30.0).softmax(-1)
        return Decision({"ports": response, "open": (1.2 - energy).clamp(0, 1)})


def build(kind: str, *, capacity=16, founders=6, debug=False):
    name = "population"
    count = {name: founders}
    controller = LocalResponse()
    genes = Genome()
    if kind == "network":
        habitat = Network(links(43, (-2, -1, 0, 1, 2)), count)
        ports = PortReceptors()
        body = Hopper()
    else:
        dim = 3 if kind == "volume" else 2
        grid = Grid(Box((3.0,) * dim, periodic=True), (12,) * dim)
        habitat = Landscape(grid, count)
        axes = circle(8) if dim == 2 else sphere(12)
        ports = Receptors(grid, "stock", axes * 0.19)
        if kind == "anchored":
            body = Anchor()
        elif kind in ("thrust", "volume", "rotor"):
            motor = Rotor if kind == "rotor" else Thruster
            body = motor(axes)
            genes = Genome(power=Trait(1.0, 0.07, 0.02, 0.6, 1.4, (1,)))
        else:
            raise ValueError(f"Unknown body {kind}")
    sensor = SensorArray(local=ports, internal=Internal("energy"))
    return Engine(
        habitat,
        {name: Organism(capacity, sensor, controller, body, genes)},
        debug=debug,
    )


@torch.no_grad()
def run(kind, steps, worlds, device, seed):
    engine = build(kind).to(device)
    state = engine.start(worlds, seed=seed)
    births = deaths = energy = 0
    for _ in range(steps):
        state, record = advance(engine, state)
        births = births + record.newborn.sum()
        deaths = deaths + record.died.sum()
        energy = energy + record.events["received"].sum()
    pop = state.groups["population"]
    return {
        "mean_alive": pop.size.float().mean().item(),
        "births": births.item(),
        "deaths": deaths.item(),
        "consumed_per_world": energy.item() / worlds,
        "max_generation": pop.generation.max().item(),
    }


def advance(engine, state):
    result = engine.step(state)
    return result.state, result.records["population"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=1171)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            {
                kind: run(kind, **vars(args))
                for kind in ("anchored", "thrust", "rotor", "volume", "network")
            },
            indent=2,
        )
    )
