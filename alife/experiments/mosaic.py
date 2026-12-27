"""Deploy frozen sampling policies in spatial worlds with finite shared stores."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import torch

from alife.core import Engine, Organism
from alife.experiments.adaptation import SEEDS, restore
from alife.habitats import Budget
from alife.habitats.mosaic import ContactBody, Mosaic, Texture
from alife.neural.sites import at_site
from alife.spatial import Box, Grid, circle, sphere

KINDS = ("rooted", "stride", "inertia", "spatial")
ROUTES = {
    "hybrid": ("hybrid", "intact"),
    "latent": ("latent", "intact"),
    "recurrent": ("recurrent", "intact"),
    "no_recall": ("hybrid", "no_recall"),
    "no_plasticity": ("hybrid", "no_plasticity"),
    "no_regulation": ("hybrid", "no_regulation"),
    "reset": ("hybrid", "reset"),
    "scrambled": ("hybrid", "intact"),
}
POLICIES = Path("results/adaptation/policies")


@dataclass(frozen=True)
class Testbed:
    steps: int = 96
    initial: int = 6
    capacity: int = 6
    reversal: int = 48
    regrowth: float = 0.06
    living: bool = False
    seed: int = 57191

    def __post_init__(self):
        if self.initial < 1 or self.initial > self.capacity or self.steps < 1:
            raise ValueError("Invalid cohort")
        if not 1 <= self.reversal < self.steps:
            raise ValueError("Choose a reversal within the evaluation")


LIFE = Testbed(
    steps=400,
    initial=8,
    capacity=24,
    reversal=200,
    regrowth=0.025,
    living=True,
    seed=69551,
)


def system(brain, kind, cfg, *, scrambled=False, genome=None, noise=0.09, drift=0.0):
    if kind not in KINDS:
        raise ValueError("Unknown body")
    d = 3 if kind == "spatial" else 2
    shape = (7,) * d if d == 3 else (18,) * d
    grid = Grid(Box(tuple(n * 0.25 for n in shape), True), shape)
    budget = (
        Budget(
            founder_energy=0.65,
            capacity=1.3,
            mature=22,
            lifespan=130,
            birth_at=0.95,
            transfer=0.44,
        )
        if cfg.living
        else Budget(
            founder_energy=10.0, capacity=12.0, lifespan=cfg.steps + 1, reproduce=False
        )
    )
    world = Mosaic(
        grid,
        {"agents": cfg.initial},
        budget,
        regrowth=cfg.regrowth,
        stock=0.072,
        dispersal=0.35,
        reversal=cfg.reversal,
    )
    sense = Texture(grid, noise=noise, scramble=scrambled, drift=drift)
    offsets = 0.30 * (sphere(8) if d == 3 else circle(8))
    body = ContactBody(
        offsets,
        rooted=kind == "rooted",
        inertia=0.55 if kind == "inertia" else 0.0,
        work=0.02,
        maintenance=0.0075,
        uptake=0.035,
    )
    organism = Organism(cfg.capacity, sense, brain, body, genome)
    return Engine(world, {"agents": organism})


def mismatch(sim, before, step):
    group = before.groups["agents"]
    grid = sim.habitat.grid
    site = step.records["agents"].actions["site"]
    point = at_site(sim.groups["agents"].sensor.positions(group.body), site)
    ideal = grid.sample(before.fields["texture"], point, linear=False)
    landed = step.state.groups["agents"].body["contact"]
    actual = grid.sample(before.fields["texture"], landed, linear=False)
    return (actual != ideal).any(-1)


@torch.no_grad()
def evaluate(sim, cfg, worlds):
    state = sim.start(worlds, seed=cfg.seed)
    readings = []
    for _ in range(cfg.steps):
        step = sim(state)
        record = step.records["agents"]
        post = step.state.groups["agents"]
        measures = [
            record.events["net"].sum(-1),
            record.events["gain"].sum(-1),
            record.events["harm"].sum(-1),
            (record.uid >= 0).sum(-1),
            post.size,
            record.died.sum(-1),
            record.newborn.sum(-1),
        ]
        if not cfg.living:
            measures.append(mismatch(sim, state, step).sum(-1))
        readings.append(torch.stack(measures, -1))
        state = step.state
    data = torch.stack(readings).cpu()
    net, gain, harm, alive, size, deaths, births, *extra = data.unbind(-1)
    total = alive.sum()
    result = {
        "net": (net.sum() / total).item(),
        "gain": (gain.sum() / total).item(),
        "harm": (harm.sum() / total).item(),
        "mean_size": size.mean().item(),
        "final_size": size[-1].mean().item(),
        "surviving_worlds": (size[-1] > 0).sum().item(),
        "births": births.sum().item(),
        "deaths": deaths.sum().item(),
        "person_ticks": total.item(),
        "full": (size == cfg.capacity).float().mean().item(),
    }
    if cfg.living:
        result.update(
            {
                "pre_change": size[cfg.reversal - 1].mean().item(),
                "census": size[9::10].mean(1).tolist(),
                "worlds_final": size[-1].int().tolist(),
                "oldest_generation": state.groups["agents"].generation.amax().item(),
            }
        )
    else:
        if not (alive == cfg.initial).all() or deaths.any() or births.any():
            raise RuntimeError("Demography confounds the fixed-cohort assay")
        curve = (net / cfg.initial).mean(1)
        i = cfg.reversal
        result.update(
            {
                "changed_material": (extra[0].sum() / total).item(),
                "pre_change": curve[max(0, i - 12) : i].mean().item(),
                "first_after": curve[i].item(),
                "late": curve[-min(12, len(curve) - i) :].mean().item(),
                "curve": curve.tolist(),
                "worlds_net": (net.mean(0) / cfg.initial).tolist(),
            }
        )
    return result


def study(
    root, cfg, worlds, device, *, seeds=SEEDS, kinds=KINDS, routes=None, drift=0.0
):
    if routes is None:
        routes = ("hybrid", "recurrent", "reset") if cfg.living else tuple(ROUTES)
    by_body = {}
    for kind in kinds:
        by_body[kind] = {}
        for name in routes:
            base, intervention = ROUTES[name]
            results = []
            for seed in seeds:
                brain, info = restore(root / f"{base}-{seed}.json.gz")
                if info["method"] != base or info["seed"] != seed:
                    raise ValueError("Unexpected transfer policy")
                brain.intervention = intervention
                sim = system(
                    brain, kind, cfg, scrambled=name == "scrambled", drift=drift
                ).to(device)
                results.append({"seed": seed, **evaluate(sim, cfg, worlds)})
            summary = {
                k: mean(r[k] for r in results)
                for k, v in results[0].items()
                if k != "seed" and not isinstance(v, list)
            }
            by_body[kind][name] = {"mean": summary, "fits": results}
            print(
                kind,
                name,
                "net",
                round(summary["net"], 3),
                "before",
                round(summary["pre_change"], 3),
                "end",
                round(summary.get("late", summary["final_size"]), 3),
                flush=True,
            )
    return {
        "protocol": asdict(cfg),
        "worlds": worlds,
        "bodies": by_body,
        "device": device,
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--worlds", type=int, default=128)
    p.add_argument("--policies", type=Path, default=POLICIES)
    p.add_argument("--living", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    config = LIFE if args.living else Testbed()
    result = study(
        args.policies,
        config,
        args.worlds,
        args.device,
        seeds=args.seeds,
        kinds=args.kinds,
    )
    path = args.out or Path("runs/lives.json" if args.living else "runs/mosaic.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
