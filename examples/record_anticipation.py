"""Follow the same first return after two contact histories or a score exchange."""

import argparse
import math
from pathlib import Path

import torch

from alife.analysis.recording import Frame, comparison, receptor_ring, rounded, save
from alife.experiments.anticipation import SEEDS, TASK, read
from alife.experiments.conflict import TestCue
from alife.experiments.evaluate_anticipation import condition
from alife.experiments.evidence_order import Ordered
from examples.record_contact import update_catalog

ROOT = Path("results/anticipation/policies")
SEED = 154177
CUE = TestCue("A", "slow")


@torch.inference_mode()
def record(root=ROOT, fit=SEEDS[0], *, seed=SEED, exchange=False):
    model = read(root, "adaptive", fit)
    probe = Ordered(1, "cpu", "original", False, receptor=TASK, seed=seed)
    cfg = probe.cfg
    origin = probe.data.fields["plan.origin"][:, 0]
    extent = 2.8
    frames = [[], []]

    def xy(value):
        return cfg.box.displacement(value[:, 0] - origin) + extent / 2

    def capture(t, fields, body, obs, decision):
        pos = xy(body["position"])
        surface = xy(fields["surfaces.position"])
        velocity = fields["surfaces.velocity"][:, 0]
        active = fields["surfaces.active"][:, 0]
        motion = body["velocity"][:, 0]
        signal = decision.signals
        weights = decision.memory["scores"][:, 0].softmax(-1)
        recall = signal["recall"][:, 0]
        signed = recall[..., 0] - recall[..., 1]
        expected = (signed * signal["attention"][:, 0]).sum(-1)
        move = signal["logits"][:, 0].softmax(-1) @ probe.course.body.directions
        radial = (move * torch.nn.functional.normalize(surface - pos, dim=-1)).sum(-1)
        for i, timeline in enumerate(frames):
            speed = motion[i].norm()
            angle = torch.atan2(motion[i, 1], motion[i, 0])
            rings = (
                receptor_ring("Forecast", signed[i : i + 1], limits=(-1, 1)),
                receptor_ring("Proximity", obs["proximity"][i], limits=(0, 1)),
                receptor_ring("Visible", obs["present"][i], limits=(0, 1)),
                receptor_ring(
                    "Speed reading", obs["spectrum"][i, :, :, -2], limits=(-1.25, 1.75)
                ),
                receptor_ring("Attention", signal["attention"][i], limits=(0, 1)),
            )
            markers = []
            if active[i]:
                markers = [
                    [
                        *map(rounded, surface[i]),
                        cfg.disc,
                        rounded(math.atan2(velocity[i, 1], velocity[i, 0])),
                    ]
                ]
            row = [
                0,
                *map(
                    rounded,
                    [
                        *pos[i],
                        cfg.radius,
                        angle,
                        speed,
                        decision.actions["motor"][i, 0],
                        cfg.reach,
                        velocity[i].norm() if active[i] else 0,
                        *weights[i],
                        *signal["levels"][i, 0, :2],
                    ],
                ),
            ]
            metrics = [
                expected[i],
                radial[i] if t >= 44 and obs["present"][i].any() else 0,
                decision.memory["valid"][i].sum(),
                body["balance"][i, 0],
            ]
            timeline.append(
                Frame(t, list(map(rounded, metrics)), [row], markers, rings=rings)
            )

    acquired = probe.learn(model, "positive", capture=capture)
    probe.run(model, acquired, CUE, capture=capture)
    left, right = frames
    if exchange:
        frames = [left[: acquired.tick], []]
        probe.run(model, condition(acquired, "swapped"), CUE, capture=capture)
        right = frames[0]
    pair = comparison(
        "Exchange four private scores"
        if exchange
        else "One return, opposite histories",
        ("Original scores" if exchange else "Appearance history", left),
        ("Borrowed scores" if exchange else "Speed history", right),
        periodic=False,
        extent=(extent, extent),
        metrics=("Forecast", "Approach", "Contacts", "Balance"),
        properties=(
            "Speed",
            "Motor",
            "Reach",
            "Surface speed",
            "Head 1",
            "Head 2",
            "Head 3",
            "Head 4",
            "Level 1",
            "Level 2",
        ),
        note=(
            "Both panels start with the same individual. Just before the return on the right, four scores are replaced by those from the speed history. Its own contact records remain intact."
            if exchange
            else "The same moving surface returns slowly at tick 44. Two contacts occurred in a different order. Both bodies had the same gains and injuries."
        ),
        optics={"relative": False, "reach": 2, "proximity": 1, "present": 2},
    )
    pair.update(
        restProperty=0,
        startTick=44,
        focusBody=0,
        landmarks=[
            [0, "First approach"],
            [18, "Fourth surface" if exchange else "Histories diverge"],
            [36, "Six outcomes"],
            [44, "Score exchange" if exchange else "Free choice"],
            [50, "Response"],
        ],
        guide=[
            f"One recorded CPU pair, fit {fit} and seed {seed}. The body must wait through six contacts. Each diamond shows a moving surface. After eight empty ticks the actor can rest or move in eight directions.",
            "At first contact, a fast surface A delivered a gain. A slowly moving A now approaches. Appearance predicts a gain and speed predicts an injury. Return geometry, appearance, velocity and action draws are identical across panels.",
            f"The test scores the approach before any new outcome. A fresh draw assigns {'a gain' if probe.novel_effect[0].item() else 'an injury'} to contact with the returning surface in both panels. The body cannot sense this in advance.",
            "Forecast combines the signed evidence for gain minus injury at visible rays, weighted by attention. A value near zero can mean uncertainty or no visible measurement. The four head weights are the normalized scores used for recall. Levels 1 and 2 are current regulatory concentrations.",
            "Approach projects the expected motor direction toward the surface before action. It is set to zero during forced rest and when the surface is invisible. A positive value points toward contact. The arrow shows the previous movement. Bearing zero always points right because this body can move in any direction without rotating its receptors.",
            "Contacts shows the number of occupied records out of eight. Balance includes gains, injuries and motor costs. Surface speed is an observer measurement. Speed reading is the local calibrated sensor used by the policy.",
        ],
    )
    return pair


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/anticipation-view"))
    p.add_argument("--fit", type=int, default=SEEDS[0])
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    torch.set_num_threads(2)
    catalog = []
    for label, swap in [("cues", False), ("swap", True)]:
        item = record(fit=args.fit, seed=args.seed, exchange=swap)
        name = f"anticipation-{label}.json"
        save(args.out / name, item)
        catalog.append(
            {"file": name, "title": item["name"], "group": "Individual learning"}
        )
        for panel in item["panels"]:
            print(
                panel["title"], panel["frames"][44][1], panel["frames"][44][2][0][9:13]
            )
    update_catalog(args.out, catalog, "anticipation-")
