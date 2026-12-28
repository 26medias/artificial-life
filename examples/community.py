"""Run competing lives and export a paired recording for the first world."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from alife.analysis.demography import mean_living
from alife.analysis.recording import comparison, observe, save
from alife.experiments.capacity import MemoryGenome
from alife.experiments.navigation import read
from alife.habitats.commons import Commons, build

POLICY = Path("results/navigation/policies/hybrid-503.json.gz")
SEED = 620153
METRICS = ("Alive", "Capacity", "Used")
PROPERTIES = (
    "Speed",
    "Age",
    "Parent",
    "Generation",
    "Family",
    "Reserve",
    "Health",
    "Capacity",
    "Used",
    "Gain",
    "Injury",
)


def snapshot(state):
    p = state.groups["residents"]
    b, f = p.body, state.fields
    capacity = p.genes["memory_capacity"]
    entries = p.memory["occupied"].sum(-1)
    speed = b["velocity"].norm(dim=-1)
    active = f["surfaces.active"][0]
    x = f["surfaces.position"][0, active]
    r = f["surfaces.radius"][0, active]
    v = f["surfaces.velocity"][0, active]
    angle = torch.atan2(v[:, 1], v[:, 0])
    marks = torch.cat([x, r[:, None], angle[:, None]], -1).cpu().tolist()
    return observe(
        state,
        "residents",
        0,
        (p.size[0], mean_living(capacity, p)[0], mean_living(entries, p)[0]),
        properties=(
            speed,
            p.age,
            p.parent,
            p.generation,
            p.genes["lineage"],
            b["balance"],
            b["health"],
            capacity,
            entries,
            b["feedback"][..., 0],
            b["feedback"][..., 1],
        ),
        markers=marks,
    )


@torch.inference_mode()
def run(model, *, predictable, steps, worlds, seed):
    cfg = Commons(predictable=predictable)
    env = build(cfg, model, MemoryGenome()).to(next(model.parameters()).device)
    state = env.start(worlds, seed=seed)
    frames = [snapshot(state)]
    births = deaths = 0
    for _ in range(steps):
        step = env.step(state)
        record = step.records["residents"]
        births = births + record.newborn.sum()
        deaths = deaths + record.died.sum()
        state = step.state
        frames.append(snapshot(state))
    population = state.groups["residents"]
    active = population.size > 0
    m = mean_living(population.genes["memory_capacity"], population)
    summary = {
        "worlds": worlds,
        "surviving_worlds": int(active.sum()),
        "alive": int(population.size.sum()),
        "births": int(births),
        "deaths": int(deaths),
        "mean_capacity_in_surviving_worlds": round(float(m[active].mean()), 4)
        if active.any()
        else None,
    }
    if summary["alive"] != 9 * worlds + summary["births"] - summary["deaths"]:
        raise RuntimeError("Missing life in population records")
    return frames, summary


def experiment(policy=POLICY, *, seed=SEED, worlds=1, steps=400, device="cpu"):
    if steps < 1:
        raise ValueError("Run at least one step")
    model, info = read(policy, device)
    if (
        not model.spec.modular
        or model.spec.stores != 8
        or model.spec.channels != Commons.channels
    ):
        raise ValueError(
            "Use a modular policy with eight entries and six material channels"
        )
    clips = []
    stats = {}
    for label, stable in (("Stable effects", True), ("Unpredictable effects", False)):
        frames, metrics = run(
            model, predictable=stable, steps=steps, worlds=worlds, seed=seed
        )
        clips.append((label, frames))
        stats[label] = metrics
    pair = comparison(
        f"Learning across generations · Fit {info['seed']}",
        *clips,
        extent=Commons().box.lengths,
        periodic=True,
        metrics=METRICS,
        properties=PROPERTIES,
        note=f"Same founders, different predictability. Select a body to see its family, energy and memory. "
        f"One pair of recorded worlds, seed {seed}. Use the population study to assess selection.",
    )
    pair["restProperty"] = 0
    pair["parentProperty"] = PROPERTIES.index("Parent")
    pair["landmarks"] = [
        [0, "Founders"],
        *([[250, "Founder age limit"]] if steps > 250 else []),
        [steps, "Final census"],
    ]
    pair["guide"] = [
        "Each diamond is a moving surface. All have the same display color. Each organism sees a noisy spectrum instead. On the left the spectrum predicts the effect across generations. On the right each new surface independently helps or hurts.",
        "A triangle points along the last movement. A circle marks rest. Opposite edges meet. The first body to intercept a surface consumes it. Occupants can overlap each other.",
        "Alive counts bodies. Capacity and Used show means across living bodies, with zero as a display placeholder for empty worlds. Capacity limits the number of stored associations. Used counts occupied entries before the current decision.",
        "The first nine IDs identify matched founders. Later IDs are assigned within each world. The same number on opposite sides can refer to unrelated individuals. Parent is −1 for founders. Family is the ID of the original founder.",
        "Each birth transfers two reserve units. Newborns inherit a possibly changed capacity and begin with empty records and fresh private state. Gain and Injury show the previous step's contacts. Those contacts enter memory on this decision.",
        "This short trajectory illustrates the mechanics. A change in one small population can arise from chance.",
    ]
    return pair, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, default=POLICY)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("runs/community.json"))
    args = p.parse_args()
    torch.set_num_threads(2)
    pair, summary = experiment(
        args.policy,
        seed=args.seed,
        steps=args.steps,
        worlds=args.worlds,
        device=args.device,
    )
    save(args.out, pair)
    print(json.dumps(summary, indent=2))
    print("Recording written to", args.out)
