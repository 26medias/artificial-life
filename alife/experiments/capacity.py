"""Selection on private association capacity in competing, reproducing populations."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.analysis.demography import change, mean_living
from alife.core import Genome
from alife.experiments.navigation import SEEDS, read
from alife.habitats.commons import Commons, build

LAW = ("stable", "random")
MODES = ("inherited", "redrawn", "free", "blocked")
ECOLOGY_SEED = 609619
GARDEN_SEED = 619733
TRAITS = ("memory_capacity", "marker")


class MemoryGenome(Genome):
    """All starting integer counts in random order, plus a neutral marker."""

    def __init__(self, maximum=8, mutation=0.2, *, redraw=False):
        super().__init__()
        if maximum < 1 or not 0 <= mutation <= 1:
            raise ValueError("Invalid capacity range or mutation probability")
        self.maximum = maximum
        self.mutation = mutation
        self.redraw = redraw

    def founders(self, layout, rng):
        n = self.maximum + 1
        blocks = (layout.slots + n - 1) // n

        def shuffled(key):
            draw = rng.fork(key).uniform(layout.worlds, blocks, n)
            return draw.argsort(-1).flatten(1)[:, : layout.slots]

        return {
            "memory_capacity": shuffled("memory_capacity"),
            "marker": shuffled("marker"),
            "lineage": torch.arange(layout.slots, device=layout.device).expand(
                layout.shape
            ),
        }

    def inherit(self, parents, rng):
        def mutate(key):
            old = parents[key]
            draw = rng.fork(key).uniform(*old.shape)
            if self.redraw:
                return (draw * (self.maximum + 1)).long()
            # Clamping means an outward mutation at a boundary is silent.
            step = (draw < self.mutation / 2).long() - (
                draw >= 1 - self.mutation / 2
            ).long()
            return (old + step).clamp(0, self.maximum)

        return {
            "memory_capacity": mutate("memory_capacity"),
            "marker": mutate("marker"),
            "lineage": parents["lineage"],
        }


class Focal(MemoryGenome):
    """Give the first founder a specific count. All others have the midpoint."""

    def __init__(self, count):
        super().__init__(mutation=0.0)
        if not 0 <= count <= self.maximum:
            raise ValueError("Impossible memory count")
        self.count = count

    def founders(self, layout, rng):
        genes = super().founders(layout, rng)
        genes["memory_capacity"].fill_(self.maximum // 2)
        genes["memory_capacity"][:, 0] = self.count
        return genes


def census(pop, maximum):
    counts = {}
    for key in (*TRAITS, "lineage"):
        # Lineage is the original founder slot, independent of its starting traits.
        bins = torch.arange(maximum + 1, device=pop.uid.device)
        counts[key] = ((pop.genes[key][..., None] == bins) & pop.alive[..., None]).sum(
            1
        )
    return {
        "size": pop.size,
        "generation": mean_living(pop.generation, pop),
        "occupied": mean_living(pop.memory["occupied"].sum(-1), pop),
        **counts,
    }


def per_step(old, new, record, capacity):
    cost = record.events
    return {
        "exposure": old.size,
        "full": (old.size == capacity).long(),
        "births": record.newborn.sum(1),
        "deaths": record.died.sum(1),
        "missed": cost["missed"].sum(1),
        "gain": cost["touch"][..., 0].sum(1),
        "harm": cost["touch"][..., 1].sum(1),
        "simultaneous": (cost["touch"].sum(-1) > 1).sum(1),
        **{
            k: cost[k].sum(1)
            for k in ("spent", "lost", "maintenance", "starved", "injured", "expired")
        },
        **{
            f"{k}_{term}": value
            for k in TRAITS
            for term, value in change(old, new, record, k).items()
        },
    }


def lists(tensors):
    return {k: v.tolist() for k, v in tensors.items()}


@torch.inference_mode()
def ecology(model, cfg, worlds, steps, seed, *, redraw=False, interval=100):
    if (
        min(worlds, steps, interval) < 1
        or not model.spec.modular
        or model.spec.stores != 8
    ):
        raise ValueError("Use a positive horizon and an eight-entry modular policy")
    max_count, slots = model.spec.stores, 18
    genome = MemoryGenome(max_count, redraw=redraw)
    env = build(cfg, model, genome, capacity=slots).to(next(model.parameters()).device)
    state = env.start(worlds, seed=seed)
    first = state.groups["residents"]
    history = [census(first, max_count)]
    times = [0]
    totals = {}
    for i in range(1, steps + 1):
        before = state.groups["residents"]
        step = env(state)
        state = step.state
        after = state.groups["residents"]
        stats = per_step(before, after, step.records["residents"], slots)
        if not totals:
            totals = {
                k: v.double() if v.is_floating_point() else v for k, v in stats.items()
            }
        else:
            for key, value in stats.items():
                totals[key].add_(value)
        if i % interval == 0 or i == steps:
            times.append(i)
            history.append(census(after, max_count))

    if not torch.equal(first.size + totals["births"] - totals["deaths"], after.size):
        raise RuntimeError("Broken population balance")
    torch.testing.assert_close(
        first.body["balance"].sum(1) + totals["gain"] - totals["lost"],
        after.body["balance"].sum(1).double(),
        atol=0.01,
        rtol=1e-4,
    )
    extant = after.size > 0
    for trait in TRAITS:
        delta = mean_living(after.genes[trait], after) - mean_living(
            first.genes[trait], first
        )
        explained = sum(
            totals[f"{trait}_{term}"] for term in ("birth", "death", "transmission")
        )
        torch.testing.assert_close(
            explained[extant], delta[extant].double(), atol=1e-4, rtol=1e-5
        )
    return {
        "seed": seed,
        "slots": slots,
        "mutation": genome.mutation,
        "redraw": redraw,
        "times": times,
        "history": lists(
            {k: torch.stack([frame[k] for frame in history]) for k in history[0]}
        ),
        "totals": lists(totals),
        "final_balance": after.body["balance"].sum(1).tolist(),
        "starting_balance": first.body["balance"].sum(1).tolist(),
        "founders": lists({k: first.genes[k][:, :9] for k in TRAITS}),
    }


@torch.inference_mode()
def garden(model, cfg, worlds, steps, seed, count):
    if min(worlds, steps) < 1 or not model.spec.modular or model.spec.stores != 8:
        raise ValueError("Use a positive horizon and an eight-entry modular policy")
    env = build(cfg, model, Focal(count)).to(next(model.parameters()).device)
    state = env.start(worlds, seed=seed)
    metrics = {}
    for _ in range(steps):
        before = state.groups["residents"]
        step = env(state)
        r = step.records["residents"]
        focal = before.uid[:, 0] == 0
        amounts = {
            "lived": focal.long(),
            "births": (r.reproduced[:, 0] & focal).long(),
            "gain": r.events["touch"][:, 0, 0] * focal,
            "harm": r.events["touch"][:, 0, 1] * focal,
            "occupied": before.memory["occupied"][:, 0].sum(-1) * focal,
            "lineage_births": (r.reproduced & (before.genes["lineage"] == 0)).sum(1),
            "lineage_deaths": (r.died & (before.genes["lineage"] == 0)).sum(1),
        }
        if not metrics:
            metrics = amounts
        else:
            for k, v in amounts.items():
                metrics[k].add_(v)
        state = step.state
    pop = state.groups["residents"]
    metrics["alive"] = (pop.uid[:, 0] == 0).long()
    metrics["lineage"] = ((pop.genes["lineage"] == 0) & pop.alive).sum(1)
    if not torch.equal(
        metrics["lineage"], 1 + metrics["lineage_births"] - metrics["lineage_deaths"]
    ):
        raise RuntimeError("Broken pedigree")
    return lists(metrics)


def save(path, data):
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_bytes(gzip.compress(raw, mtime=0))
    pending.replace(path)


def study(
    policies,
    out,
    device,
    *,
    seeds=SEEDS,
    worlds=128,
    steps=2100,
    garden_worlds=512,
    garden_steps=200,
    modes=MODES,
    laws=LAW,
    gardens=True,
    ecology_seed=ECOLOGY_SEED,
    garden_seed=GARDEN_SEED,
):
    start = time.monotonic()
    for seed in seeds:
        brain, report = read(policies / f"hybrid-{seed}.json.gz", device)
        if (
            report["method"] != "hybrid"
            or report["seed"] != seed
            or report["world"].get("prior", "balanced") != "balanced"
        ):
            raise ValueError("Unexpected policy")
        for law in laws:
            cfg = Commons(predictable=law == "stable")
            meta = {
                "policy": seed,
                "torch": str(torch.__version__),
                "device": str(device),
                "law": law,
            }
            for mode in modes:
                brain.intervention = "no_recall" if mode == "blocked" else "intact"
                ecology_cfg = replace(cfg, upkeep=0.0) if mode == "free" else cfg
                result = ecology(
                    brain,
                    ecology_cfg,
                    worlds,
                    steps,
                    ecology_seed,
                    redraw=mode == "redrawn",
                )
                save(
                    out / f"{law}-{mode}-{seed}.json.gz",
                    {
                        **meta,
                        "mode": mode,
                        "commons": asdict(ecology_cfg),
                        "intervention": brain.intervention,
                        "worlds": worlds,
                        **result,
                    },
                )
                n = torch.tensor(result["history"]["size"][-1])
                hist = torch.tensor(result["history"]["memory_capacity"][-1])
                avg = (hist.float() @ torch.arange(9).float()) / n.clamp_min(1)
                print(
                    seed,
                    law,
                    mode,
                    "extant",
                    int((n > 0).sum()),
                    "mean N",
                    round(n.float().mean().item(), 3),
                    "entries",
                    round(avg[n > 0].mean().item(), 3) if (n > 0).any() else None,
                    "s",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            if gardens:
                brain.intervention = "intact"
                curves = {}
                for count in range(9):
                    curves[count] = garden(
                        brain, cfg, garden_worlds, garden_steps, garden_seed, count
                    )
                    print(
                        seed,
                        law,
                        "garden",
                        count,
                        "lineage",
                        round(sum(curves[count]["lineage"]) / garden_worlds, 3),
                        "s",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
                save(
                    out / f"{law}-garden-{seed}.json.gz",
                    {
                        **meta,
                        "mode": "garden",
                        "commons": asdict(cfg),
                        "seed": garden_seed,
                        "worlds": garden_worlds,
                        "steps": garden_steps,
                        "dose": curves,
                    },
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--policies", type=Path, default=Path("runs/navigation"))
    p.add_argument("--out", type=Path, default=Path("runs/capacity"))
    p.add_argument("--worlds", type=int, default=128)
    p.add_argument("--steps", type=int, default=2100)
    p.add_argument("--garden-worlds", type=int, default=512)
    p.add_argument("--garden-steps", type=int, default=200)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--modes", nargs="*", choices=MODES, default=MODES)
    p.add_argument("--laws", nargs="+", choices=LAW, default=LAW)
    p.add_argument("--gardens", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ecology-seed", type=int, default=ECOLOGY_SEED)
    p.add_argument("--garden-seed", type=int, default=GARDEN_SEED)
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
