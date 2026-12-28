"""Evolve private neural weights by individual energy across patch generations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.core import Layout, RandomStream, gather
from alife.core.generations import offspring
from alife.experiments.archive import load, save
from alife.habitats.signaling import Patch, arrange
from alife.learning.signaling import ClearingCourse, Schedule
from alife.neural.traces import HeritableTraceBrain

SEEDS = (101009, 101021, 101027, 101051)
CONDITIONS = {
    "mixed": 0.0,
    "intermediate": 0.1,
    "siblings": 1.0,
    "isolation": 1.0,
    "drift": 1.0,
    "standing": 1.0,
}


@dataclass(frozen=True)
class Design:
    worlds: int = 16
    population: int = 256
    generations: int = 3000
    hidden: int = 8
    retention: float = 0.7
    scale: float = 0.55
    mutation: float = 0.18
    changes: float = 1.0
    distance: int = 1
    cost: float = 0.008
    initial: float = 3.0
    interval: int = 100

    def __post_init__(self):
        if (
            min(self.population, self.worlds, self.generations, self.interval) < 1
            or self.population % 2
        ):
            raise ValueError("Use positive dimensions and an even population")
        if self.initial <= 2 + Patch().steps * self.cost:
            raise ValueError("A parent lottery must have a positive budget")

    def setup(self, name):
        if name not in CONDITIONS:
            raise ValueError("Unknown condition")
        cfg = Patch(
            cost=self.cost, distance=self.distance, isolated=name == "isolation"
        )
        brain = HeritableTraceBrain(hidden=self.hidden, retention=self.retention)
        genome = brain.spec.genome(
            scale=self.scale,
            mutation=self.mutation,
            changes=0 if name == "standing" else self.changes,
        )
        return cfg, brain, genome


def pair_genes(genes):
    return {k: v.reshape(-1, 2, *v.shape[2:]) for k, v in genes.items()}


def encode(genes):
    """Repeated synapse values share a dictionary. Float32 bits round-trip."""
    result = {}
    for k, v in genes.items():
        values, idx = torch.unique(v.flatten(), return_inverse=True)
        result[k] = {
            "shape": list(v.shape),
            "values": values.tolist(),
            "indices": idx.tolist(),
        }
    return result


def decode(data):
    result = {}
    for name, table in data.items():
        index = torch.tensor(table["indices"], dtype=torch.long)
        values = torch.tensor(table["values"], dtype=torch.float32)
        if (
            not values.isfinite().all()
            or (index < 0).any()
            or (index >= len(values)).any()
        ):
            raise ValueError("Invalid weight archive")
        result[name] = values[index].view(*table["shape"])
    return result


def founders(params, arm, seed, device="cpu"):
    _, _, genome = params.setup(arm)
    layout = Layout(params.worlds, params.population, torch.device(device))
    return genome.founders(layout, RandomStream(seed, device, "initialize"))


def mean_metrics(data):
    return {
        k: torch.stack([r[k] for r in data]).double().mean(0).tolist() for k in data[0]
    }


def intake(trial, plan, layout):
    success = trial.events["touch"][-1, ..., 0]

    def frequency(x):
        return x.view(*layout.shape).mean(1)

    return {
        "exposed": 2 * frequency(success * (plan.first != 0)),
        "neighbor": 2 * frequency(success * (plan.first == 0)),
        "balance": frequency(trial.body["balance"]),
        "released": frequency(trial.events["release"].sum((0, 3))),
    }


@torch.inference_mode()
def evolve(
    params, arm, seed, device="cpu", *, verbose=False, sense_own=True, transmission=None
):
    cfg, brain, genome = params.setup(arm)
    device = torch.device(device)
    course = ClearingCourse(cfg, device)
    group = Layout(params.worlds, params.population, device)
    sites = Layout(params.worlds * params.population // 2, 2, device)
    genes = founders(params, arm, seed, device)
    labels = torch.arange(params.population, device=device).expand(group.shape)
    history, block = [], []
    for t in range(params.generations):
        rng = RandomStream(seed, device, "trace", str(t), "environment")
        plan = Schedule(**arrange(cfg, sites, rng))
        trial = course.run(
            brain,
            plan,
            None,
            inherited=pair_genes(genes),
            sense_own=sense_own,
            isolated=None if transmission is None else not transmission,
        )
        metrics = intake(trial, plan, group)
        weights = trial.body["balance"].view(*group.shape) + params.initial
        if arm == "drift":
            weights = torch.ones_like(weights)
        genes, parents = offspring(
            genes,
            genome,
            weights,
            rng=RandomStream(seed, device, "lottery", str(t)),
            shared_parent=CONDITIONS[arm],
        )
        labels = gather(labels, parents)
        metrics["same_parent"] = (parents[:, 0::2] == parents[:, 1::2]).float().mean(1)
        block.append(metrics)
        if (t + 1) % params.interval == 0 or t + 1 == params.generations:
            lineages = (
                torch.zeros_like(labels).scatter_add_(
                    1, labels, torch.ones_like(labels)
                )
                > 0
            ).sum(1)
            row = {
                "generation": t + 1,
                "count": len(block),
                **mean_metrics(block),
                "lineages": lineages.tolist(),
            }
            history.append(row)
            if verbose and ((t + 1) % 500 == 0 or t + 1 == params.generations):
                print(
                    seed,
                    arm,
                    t + 1,
                    *[
                        round(sum(row[k]) / params.worlds, 4)
                        for k in ("exposed", "neighbor", "released", "lineages")
                    ],
                    flush=True,
                )
            block.clear()
    if any(not v.isfinite().all() for v in genes.values()):
        raise RuntimeError("Invalid neural weights after selection")
    return genes, {
        "arm": arm,
        "seed": seed,
        "device": str(device),
        "torch": str(torch.__version__),
        "design": asdict(params),
        "sense_own": sense_own,
        "transmission": (not cfg.isolated) if transmission is None else transmission,
        "loci": brain.spec.loci,
        "history": history,
        "families": labels.tolist(),
    }


def export(path, genes, report):
    weights = encode(genes)
    torch.testing.assert_close(
        {k: v.cpu() for k, v in genes.items()}, decode(weights), rtol=0, atol=0
    )
    save(path, {"format": "heritable-1", "report": report, "weights": weights})


def read(path):
    data = load(path)
    if data["format"] != "heritable-1":
        raise ValueError("Unknown population archive")
    info = data["report"]
    params = Design(**info["design"])
    _, brain, _ = params.setup(info["arm"])
    genes = decode(data["weights"])
    if set(genes) != set(brain.spec.shapes) or any(
        x.shape != (params.worlds, params.population, *brain.spec.shapes[k])
        or x.abs().max() > 4
        for k, x in genes.items()
    ):
        raise ValueError("Malformed inherited circuit")
    return genes, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument(
        "--conditions", choices=CONDITIONS, nargs="+", default=list(CONDITIONS)
    )
    p.add_argument("--out", type=Path, default=Path("runs/origin"))
    p.add_argument("--worlds", type=int, default=Design.worlds)
    p.add_argument("--population", type=int, default=Design.population)
    p.add_argument("--generations", type=int, default=Design.generations)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    start = monotonic()
    params = Design(
        worlds=args.worlds, population=args.population, generations=args.generations
    )
    for seed in args.seeds:
        for condition in args.conditions:
            path = args.out / f"{condition}-{seed}.json.gz"
            if args.resume and path.exists():
                _, r = read(path)
                if (r["design"], r["arm"], r["seed"], r["device"]) != (
                    asdict(params),
                    condition,
                    seed,
                    args.device,
                ):
                    raise ValueError("Existing data has another design")
                continue
            genes, metadata = evolve(params, condition, seed, args.device, verbose=True)
            export(path, genes, metadata)
            print("Saved", path, "elapsed", round(monotonic() - start, 2), flush=True)
