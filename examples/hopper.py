"""Follow a single feeding decision in a world made of connected sites.

Run 'python -m examples.hopper'. Both branches start at the same site.
The public site numbers appear only in the observer's trace.
"""

import torch

from alife.core import Engine, Organism, SensorArray
from alife.habitats import Hopper, Network, PortReceptors, links
from alife.spatial.sensors import Internal
from examples.transfer import LocalResponse


def build():
    # Each site connects to two on either side and to itself.
    world = Network(links(43, (-2, -1, 0, 1, 2)), {"population": 1})
    senses = SensorArray(local=PortReceptors(), internal=Internal("energy"))
    animal = Organism(
        capacity=1, sensor=senses, controller=LocalResponse(), body=Hopper()
    )
    return Engine(world, {"population": animal})


def trace(engine, state):
    step = engine.step(state)
    record = step.records["population"]
    site = state.groups["population"].body["node"].item()
    after = step.state.groups["population"].body
    return {
        "start": site,
        "sites": state.fields["links"][0, site].tolist(),
        "food": record.observations["local.samples"].flatten().tolist(),
        "energy": record.observations["internal.energy"].item(),
        "weights": record.actions["ports"].flatten().tolist(),
        "opening": record.actions["open"].item(),
        "choice": record.intents["port"].item(),
        "end": after["node"].item(),
        "intake": record.events["received"].item(),
        "cost": record.events["spent"].item(),
        "remaining": after["energy"].item(),
    }


@torch.no_grad()
def compare(seed=1171):
    engine = build()
    before = engine.start(seed=seed)
    first = trace(engine, before)
    branch = before.clone()
    branch.fields["stock"][0, first["end"]] = 0
    return first, trace(engine, branch)


if __name__ == "__main__":
    for label, result in zip(
        ("Original", "Remove the richest patch"), compare(), strict=True
    ):
        print(f"\n{label}")
        print("Sites visible to the reader", *result["sites"])
        for name in ("food", "weights"):
            print(name, *(f"{x:.4f}" for x in result[name]))
        print("Intake opening", f"{result['opening']:.0%}")
        print("Site", result["start"], "→", result["end"])
        print(
            "Energy",
            f"{result['energy']:.4f} + {result['intake']:.4f} − {result['cost']:.4f} = {result['remaining']:.4f}",
        )
