"""Can inherited choice rules maintain sampling of a presently costly option?"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.core import Engine, Organism, RandomStream, gather
from alife.core.generations import offspring
from alife.experiments.archive import decode, encode, load, save
from alife.habitats.extraction import Assembly, Extraction, Yields
from alife.habitats.inlets import Filters, Taps
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable
from alife.neural.choices import InheritedChoice
from alife.neural.repertoire import Repertoire, RepertoireGenome, separate

SEEDS = tuple(range(180101, 180105))
ARMS = ("rise", "fixed", "fall", "drift")
ROOT = Path("runs/prospecting")
GROUP = Extraction.name
TICKS = 64


@dataclass(frozen=True)
class Design:
    worlds: int = 16
    population: int = 256
    generations: int = 2000
    interval: int = 100
    yields: Yields = Yields()
    hidden: int = 4
    retention: float = 0.3
    scale: float = 3.0
    spread: float = 0.55
    mutation: float = 0.18
    changes: float = 1.0
    bound: float = 4.0

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n < 1
                for n in (self.worlds, self.population, self.generations, self.interval)
            )
            or self.generations % self.interval
        ):
            raise ValueError("Use positive sizes and complete blocks of generations")

    def parts(self):
        choice = InheritedChoice(
            hidden=self.hidden, retention=self.retention, scale=self.scale
        )
        genes = choice.spec.genome(
            scale=self.spread,
            mutation=self.mutation,
            changes=self.changes,
            bound=self.bound,
        )
        return choice, genes


DEFAULT = Design()


def build(design=DEFAULT):
    selector, genome = design.parts()
    brain = Repertoire(Assembly(), 2, "intake", selector=selector)
    group = Organism(
        design.population, Taps(), brain, genome=RepertoireGenome(Filters(2), genome)
    )
    return Engine(Extraction(design.yields), {GROUP: group})


def schedule(fields, arm, rng):
    """Opening and closing ages are hidden from the sensory and motor pathways."""
    blank = torch.zeros_like(fields["alternative"])
    full = blank + TICKS
    chance = rng.fork("availability").uniform(*blank.shape)
    change = 12 + (rng.fork("when").uniform(*blank.shape) * 41).long()
    if arm in ("rise", "drift"):
        start, end = change, (chance < 0.75) * full
    elif arm == "fall":
        start, end = blank, (chance < 0.75) * change
    elif arm == "fixed":
        start, end = blank, (chance < 0.375) * full
    elif arm in ("poor", "rich", "midpoint"):
        start = (blank + 32) if arm == "midpoint" else blank
        end = blank if arm == "poor" else full
    else:
        raise ValueError("Unknown availability schedule")
    return {**fields, "opening": torch.minimum(start, end), "closing": end}


def harvest(before, step):
    events = step.records[GROUP].events
    return torch.stack([events[k] for k in ("received", "alternative", "rich")], -1)


class Lifetime:
    """Fresh lives driven by a common set of flows, draws and parent lotteries."""

    def __init__(self, design, seed, device, *, capture=0, measure=harvest):
        self.design, self.seed = design, seed
        self.engine = build(design).to(device)
        self.birth = self.engine.start(design.worlds, seed=seed)
        self.device = self.birth.device
        self.layouts = self.engine.layouts(design.worlds)
        self.requests = signature(self.engine, self.birth)
        self.segment = Segment(self.engine, measure, capture=capture)
        self.genome = self.engine.groups[GROUP].genome

    @property
    def founders(self):
        return self.birth.groups[GROUP].genes

    def key(self, index):
        if not 0 <= index < 2**32 - 1:
            raise ValueError("Invalid lifetime index")
        return (self.seed << 32) + index + 1

    def start(self, genes, index, arm):
        key = self.key(index)
        rng = RandomStream(key, self.device, "initial")
        fields = self.engine.habitat.start(self.layouts, rng.fork("habitat")).fields
        fields = schedule(fields, arm, rng.fork("schedule"))
        # For these bodies both activity and intake start at zero, for every genotype.
        group = replace(self.birth.groups[GROUP], genes=genes)
        state = replace(self.birth, seed=key, fields=fields, groups={GROUP: group})
        return state, DrawTable(TICKS, self.device, key, self.requests)

    def generation(self, genes, index, arm):
        state, draws = self.start(genes, index, arm)
        _, trace = self.segment(state, draws, TICKS)
        intake, alternative, rich = trace.unbind(-1)
        total = intake.sum(0)
        weights = torch.ones_like(total) if arm == "drift" else total
        fresh, parents = offspring(
            genes,
            self.genome,
            weights,
            rng=RandomStream(state.seed, self.device, "birth"),
        )
        measurements = torch.stack(
            (
                total.mean(1),
                alternative.mean((0, 2)),
                rich.mean((0, 2)),
                (alternative == rich).float().mean((0, 2)),
            ),
            -1,
        )
        return fresh, parents, measurements


@torch.inference_mode()
def evolve(arm, seed, *, design=DEFAULT, device="cpu", capture=0, verbose=False):
    if arm not in ARMS:
        raise ValueError("Unknown selection environment")
    trial = Lifetime(design, seed, device, capture=capture)
    genes = trial.founders
    ids = torch.arange(design.population, device=device).expand(design.worlds, -1)
    history, block = [], []
    start = monotonic()
    for index in range(design.generations):
        genes, parents, measured = trial.generation(genes, index, arm)
        ids = gather(ids, parents)
        block.append(measured)
        if (index + 1) % design.interval:
            continue
        values = torch.stack(block).double().mean(0).cpu()
        block.clear()
        survivors = torch.zeros_like(ids).scatter_(1, ids, 1).sum(1)
        row = {
            "generation": index + 1,
            "founders": survivors.tolist(),
            **{
                k: x.tolist()
                for k, x in zip(
                    ("food", "alternative", "rich", "better"),
                    values.unbind(-1),
                    strict=True,
                )
            },
        }
        history.append(row)
        if verbose:
            print(
                seed,
                arm,
                index + 1,
                *[round(float(x), 5) for x in values.mean(0)],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    return {
        "design": asdict(design),
        "arm": arm,
        "seed": seed,
        "history": history,
        "genes": encode({k: v.cpu() for k, v in separate(genes)[1].items()}),
        "ancestors": ids.tolist(),
    }


def validate(data, arm, seed, design=DEFAULT):
    """Restore the newborn synapses and check demographic accounting."""
    if arm not in ARMS or (
        data["design"] != asdict(design) or data["arm"] != arm or data["seed"] != seed
    ):
        raise ValueError("Different evolutionary conditions")
    selector, _ = design.parts()
    genes = decode(data["genes"])
    shape = (design.worlds, design.population)
    if set(genes) != set(selector.gene_shapes) or any(
        x.shape != (*shape, *selector.gene_shapes[k]) or x.abs().max() > design.bound
        for k, x in genes.items()
    ):
        raise ValueError("Invalid selector cohort")
    ids = torch.tensor(data["ancestors"])
    if (
        ids.dtype != torch.long
        or ids.shape != shape
        or ids.min() < 0
        or ids.max() >= shape[1]
    ):
        raise ValueError("Invalid ancestor identifiers")
    history = data["history"]
    if len(history) != design.generations // design.interval:
        raise ValueError("Incomplete history")
    remaining = torch.full((shape[0],), shape[1], dtype=torch.long)
    for i, row in enumerate(history, start=1):
        counts = torch.tensor(row["founders"])
        if (
            row["generation"] != i * design.interval
            or counts.shape != remaining.shape
            or counts.dtype != torch.long
            or counts.min() < 1
            or (counts > remaining).any()
        ):
            raise ValueError("Invalid number of founding families")
        remaining = counts
        for name in ("alternative", "rich", "better", "food"):
            x = torch.tensor(row[name], dtype=torch.float64)
            lo, hi = (
                (0, 1)
                if name != "food"
                else (
                    design.yields.base * TICKS - 1e-4,
                    (design.yields.base + design.yields.rich) * TICKS + 1e-4,
                )
            )
            if x.shape != remaining.shape or not ((x >= lo) & (x <= hi)).all():
                raise ValueError("Invalid block measurement")
    if not torch.equal(remaining, torch.zeros_like(ids).scatter_(1, ids, 1).sum(1)):
        raise ValueError("Founding lineages do not match")
    return genes


def original(out, seed, design, device, *, reuse, reproduce):
    """Archive the common starting cohort once, including for CPU-only readers."""
    path = out / f"founders-{seed}.json.gz"
    if not reuse or reproduce:
        with torch.inference_mode():
            birth = build(design).to(device).start(design.worlds, seed=seed)
            _, synapses = separate(birth.groups[GROUP].genes)
            values = {k: v.tolist() for k, v in synapses.items()}
            if not reuse:
                save(path, {"design": asdict(design), "seed": seed, "genes": values})
    record = load(path)
    if (
        record["design"] != asdict(design)
        or record["seed"] != seed
        or (reproduce and record["genes"] != values)
    ):
        raise ValueError("Incompatible founding conditions")
    genes = {
        k: torch.tensor(x, dtype=torch.float32) for k, x in record["genes"].items()
    }
    shapes = design.parts()[0].gene_shapes
    if genes.keys() != shapes.keys() or any(
        x.shape != (design.worlds, design.population, *shapes[k])
        or not x.isfinite().all()
        or x.abs().max() > design.bound
        for k, x in genes.items()
    ):
        raise ValueError("Invalid starting synapses")
    return genes


def study(
    out=ROOT,
    *,
    seeds=SEEDS,
    arms=ARMS,
    device="cpu",
    capture=0,
    resume=False,
    audit=False,
    reproduce=False,
    design=DEFAULT,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) - set(SEEDS)
        or not arms
        or len(set(arms)) != len(arms)
        or set(arms) - set(ARMS)
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Choose distinct seeds, conditions and one operating mode")
    for seed in seeds:
        existing = (out / f"founders-{seed}.json.gz").exists()
        original(
            out,
            seed,
            design,
            device,
            reuse=audit or reproduce or (resume and existing),
            reproduce=reproduce or (resume and existing),
        )
        for arm in arms:
            path = out / f"{arm}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                saved = load(path)
                validate(saved["cohort"], arm, seed, design)
            if not reuse or reproduce:
                cohort = evolve(
                    arm,
                    seed,
                    design=design,
                    device=device,
                    capture=capture,
                    verbose=True,
                )
                validate(cohort, arm, seed, design)
                if reproduce:
                    if cohort != saved["cohort"]:
                        raise ValueError("Evolution changed on repeat")
                else:
                    save(
                        path,
                        {
                            "cohort": cohort,
                            "torch": str(torch.__version__),
                            "device": str(device),
                            "capture": capture,
                        },
                    )
            print("verified", seed, arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--capture", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--reproduce", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
