"""Export only extra mount locations and measurement noise for the body editor."""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch

from alife.core import RandomStream
from alife.experiments import roaming as r
from alife.habitats.roaming import mount_noise
from examples.body_plan import REACH, BodyPlan, assemble
from tools.export_bloom import BATCH, FIT, SEED, STEPS, WORLDS, encode, histories

OUTPUT = Path("docs/body-data.json")


def mounts(model):
    points = {}
    for reach in REACH:
        sim = assemble(BodyPlan("11111111", reach), model)
        body = sim.start(BATCH, seed=SEED).groups["bodies"].body
        points[str(reach)] = (body["offsets"] @ body["basis"])[:WORLDS, 0]
    noise = []
    for t in range(STEPS):
        rng = RandomStream(SEED, "cpu", "step", str(t), "populations", "bodies")
        noise.append(mount_noise(rng.fork("sensor"), "between", BATCH, 1))
    return {
        "version": 1,
        "seed": SEED,
        "worlds": [
            {
                "points": {k: v[i].tolist() for k, v in points.items()},
                "between": encode(torch.stack([x[i] for x in noise])),
            }
            for i in range(WORLDS)
        ],
    }


def plans():
    yield BodyPlan()
    yield BodyPlan(walk=True)
    # Every tip count, reach, body type and recall setting, including
    # asymmetries and a rotated four-arm case with none of the original tips.
    order = (5, 1, 6, 0, 3, 7, 2, 4)
    for n in range(1, 9):
        arms = "".join("1" if i in order[:n] else "0" for i in range(8))
        for j, reach in enumerate(REACH):
            yield BodyPlan(arms, reach, (n + j) % 2 == 0, (n // 2 + j) % 2 == 0)
    yield BodyPlan("01010101", walk=True, recall=False)


@torch.inference_mode()
def export(check=False):
    torch.set_num_threads(1)
    model = r.h.read(r.ROOT, "immediate", FIT)
    content = json.dumps(mounts(model), separators=(",", ":"), allow_nan=False) + "\n"
    if not check:
        OUTPUT.write_text(content)
        return
    if OUTPUT.read_text() != content:
        raise ValueError("Regenerate the body editor's mount positions and noise")
    cases = [
        {
            "plan": asdict(plan),
            "options": {"walk": plan.walk, "recall": plan.recall},
            "change": None,
            "expected": histories(assemble(plan, model)),
        }
        for plan in plans()
    ]
    subprocess.run(
        ["node", "tools/check_bloom.cjs"],
        input=json.dumps(cases, allow_nan=False).encode(),
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    export(parser.parse_args().check)
