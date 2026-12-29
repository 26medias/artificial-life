"""Assemble the body saved by the browser and test it in the PyTorch habitat."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from alife.core import Sensor
from alife.experiments import roaming
from alife.habitats import roaming as meadow
from alife.spatial import circle
from examples.record_roaming import FIT, SEED

REACH = (0.8, 1.2, 1.8)
SHORES = 16
BATCH = roaming.DEFAULT.worlds
STEPS = roaming.DEFAULT.steps


@dataclass(frozen=True)
class BodyPlan:
    """One bit per mounting point in clockwise order, starting at local +x."""

    arms: str = "10101010"
    reach: float = 1.2
    walk: bool = False
    recall: bool = True
    version: int = 1

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError("Unknown body plan version")
        if (
            not isinstance(self.arms, str)
            or len(self.arms) != 8
            or "1" not in self.arms
            or set(self.arms) - {"0", "1"}
        ):
            raise ValueError("Use eight binary digits with at least one arm")
        if self.reach not in REACH:
            raise ValueError("Use a reach of 0.8, 1.2 or 1.8")
        if type(self.walk) is not bool or type(self.recall) is not bool:
            raise ValueError("Use true or false for walk and recall")

    @property
    def mounts(self):
        return [i for i, a in enumerate(self.arms) if a == "1"]

    def offsets(self):
        return (circle(8) * self.reach)[self.mounts]

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or data.keys() != asdict(cls()).keys():
            raise ValueError("Expected a complete versioned body plan")
        return cls(**data)


def mount_noise(rng, key, *shape, dtype=torch.float32):
    return 0.025 * rng.fork(key).normal(*shape, 4, 6, dtype=dtype)


class MountedTips(Sensor):
    """A tip retains the same measurement error when another tip is removed."""

    def __init__(self, receptors, mounts):
        super().__init__()
        self.receptors = receptors
        self.register_buffer("mounts", torch.tensor(mounts))

    def forward(self, state, group, rng):
        obs = self.receptors(state, group, rng)
        sites = obs["sites"]
        # Keep Nori's four original readings. Interleave a separate stream for
        # the four new arms. The brain receives only the attached receptors.
        first, extra = (
            mount_noise(rng, key, *sites.shape[:2], dtype=sites.dtype)
            for key in ("measurement", "between")
        )
        noise = torch.stack((first, extra), -2).flatten(-3, -2)
        return {**obs, "sites": sites + noise.index_select(-2, self.mounts)}


def assemble(plan, network):
    controller = network if plan.recall else roaming.Blocked(network)
    engine = meadow.build(
        controller,
        offsets=plan.offsets(),
        anchored=not plan.walk,
        meal=roaming.h.MEAL,
        noise=0.0,
    )
    animal = engine.groups["bodies"]
    animal.sensor = MountedTips(animal.sensor, plan.mounts)
    return engine


@torch.inference_mode()
def outcomes(engine, *, seed=SEED, worlds=BATCH, count=SHORES):
    """Keep the study's full tensor size so its first 16 starts are identical."""
    state = engine.start(worlds, seed=seed)
    results = [[] for _ in range(min(worlds, count))]
    for _ in range(STEPS):
        step = engine(state)
        active = state.groups["bodies"].alive[:count, 0]
        record = step.records["bodies"]
        for i in active.nonzero().flatten().tolist():
            results[i].append(
                {
                    "action": int(record.actions["intake"][i, 0]),
                    "after": record.events["after"][i, 0].tolist(),
                    "alive": bool(step.state.groups["bodies"].alive[i, 0]),
                }
            )
        state = step.state
    return results


def reason(last):
    if last["alive"]:
        return "alive"
    return "out of energy" if last["after"][0] == 0 else "too injured"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, nargs="?", help="A downloaded body plan")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = BodyPlan.load(args.plan) if args.plan else BodyPlan(walk=True)
    print(json.dumps(asdict(plan)))
    network = roaming.h.read(roaming.ROOT, "immediate", FIT)
    control = outcomes(assemble(BodyPlan(), network), seed=args.seed)
    edited = outcomes(assemble(plan, network), seed=args.seed)
    print(f"{'Shore':>5}   {'Rooted Nori':<22}  Your body")
    for i, (a, b) in enumerate(zip(control, edited, strict=True), 1):
        print(f"{i:5}   {len(a):2}  {reason(a[-1]):<18}  {len(b):2}  {reason(b[-1])}")


if __name__ == "__main__":
    main()
