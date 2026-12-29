"""Assemble the body saved by the browser and test it in the PyTorch habitat."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from alife.experiments import roaming
from alife.habitats import roaming as meadow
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

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or data.keys() != asdict(cls()).keys():
            raise ValueError("Expected a complete versioned body plan")
        return cls(**data)


def assemble(plan, network):
    controller = network if plan.recall else roaming.Blocked(network)
    return meadow.mounted(controller, plan.mounts, reach=plan.reach, walk=plan.walk)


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
