"""Selection on individual time alive in arenas with intact or dispersed litters."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.core import Engine, Genome, Layout, Organism, RandomStream, Trait, gather
from alife.core.generations import litters
from alife.experiments.archive import decode, encode, load, save
from alife.habitats.pursuit import AngularEye, Arena, HeadingBody, Pursuit
from alife.neural.steering import AngularPolicy

SEEDS = (105019, 105031)
PLACEMENT = ("together", "dispersed")
SIGHT = ("intact", "occluded")
ATTACK = ("direct", "interference")


@dataclass(frozen=True)
class Selection:
    populations: int = 16
    groups: int = 32
    generations: int = 512
    steps: int = 128
    spread: float = 0.55
    mutation: float = 0.18
    hidden: int = 5
    projection_steps: int = 4

    def __post_init__(self):
        if (
            min(
                self.populations,
                self.groups,
                self.generations,
                self.steps,
                self.hidden,
                self.projection_steps,
            )
            < 1
        ):
            raise ValueError("Positive population and trial dimensions required")

    def habitat(self, kind):
        if kind not in (*ATTACK, "drift"):
            raise ValueError("Unknown selection condition")
        return Arena(
            interference=float(kind == "interference"),
            projection_steps=self.projection_steps,
        )

    def inheritance(self):
        width = AngularPolicy(self.habitat("direct").rays, self.hidden).dimensions
        return Genome(
            steering=Trait(
                0.0,
                spread=self.spread,
                mutation=self.mutation,
                shape=(width,),
                low=-4.0,
                high=4.0,
                probability=1 / width,
            )
        )


class PopulationGenome(Genome):
    """Load pre-existing weights with independent values for every slot."""

    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", values)

    def founders(self, layout, rng):
        if self.values.shape[:2] != layout.shape:
            raise ValueError("Supply one genotype per body")
        return {"steering": self.values}


def community(arena, weights, *, eye="intact", hidden=5):
    policy = AngularPolicy(arena.rays, hidden)
    if weights.ndim != 3 or weights.shape[1:] != (arena.count, policy.dimensions):
        raise ValueError("Incompatible steering weights")
    bodies = Organism(
        arena.count,
        AngularEye(arena, eye),
        policy,
        HeadingBody(arena),
        PopulationGenome(weights),
    )
    return Engine(Pursuit(arena), {"cohort": bodies}).to(weights.device)


def exposure(sim, worlds, seed, steps):
    if steps < 1 or not sim.habitat.cfg.lethal or not sim.habitat.cfg.threat:
        raise ValueError("Survival requires a lethal hazard and positive horizon")
    state = sim.start(worlds, seed=seed)
    alive = state.groups["cohort"].alive
    total = torch.zeros_like(alive, dtype=torch.long)
    for _ in range(steps):
        total = total + alive
        state = sim(state).state
        alive = state.groups["cohort"].alive
    return total, alive


def sampling(config, arena, device, seed):
    spec = config.inheritance()
    layout = Layout(
        config.populations, config.groups * arena.count, torch.device(device)
    )
    genes = spec.founders(layout, RandomStream(seed, device, "founders"))
    return spec, layout, genes


def label_count(labels):
    counts = torch.zeros_like(labels).scatter_add_(1, labels, torch.ones_like(labels))
    return counts.ne(0).sum(1)


def related(parents, size):
    p = parents.unflatten(1, (-1, size))
    share = (p[..., None, :] == p[..., :, None]).sum((-1, -2)) - size
    return share.sum(1)


def tag(attack, sight, placement, seed):
    return f"{attack}-{sight}-{placement}-{seed}.json.gz"


@torch.inference_mode()
def evolve(config, seed, device, attack, sight, placement, *, verbose=False):
    if placement not in PLACEMENT or sight not in SIGHT:
        raise ValueError("Unknown phenotype")
    arena = config.habitat(attack)
    width = arena.count
    genome, layout, genes = sampling(config, arena, device, seed)
    n = layout.slots
    weights = genes["steering"]
    device = weights.device
    values = torch.empty_like(weights).view(-1, width, weights.shape[-1])
    sim = community(arena, values, eye=sight, hidden=config.hidden)
    family = torch.arange(n, device=device).expand(layout.shape)
    clock = monotonic()
    stats = []
    for step in range(config.generations):
        if attack != "drift":
            values.copy_(weights.view_as(values))
            time, left = exposure(sim, len(values), seed * 10000 + step, config.steps)
            scores = time.view(*layout.shape).float()
            survivors = left.view(*layout.shape).sum(1)
        else:
            scores = torch.ones_like(weights[..., 0])
            survivors = torch.full_like(scores[:, 0], -1, dtype=torch.long)
        child, parents, _ = litters(
            {"steering": weights},
            genome,
            scores,
            rng=RandomStream(seed, device, "birth", str(step)),
            size=width,
            disperse=placement == "dispersed",
        )
        family = gather(family, parents)
        weights = child["steering"]
        stats.append(
            torch.stack(
                [
                    scores.long().sum(1),
                    survivors,
                    label_count(parents),
                    label_count(family),
                    related(parents, width),
                ],
                -1,
            )
        )
        if verbose and ((step + 1) % 32 == 0 or step + 1 == config.generations):
            avg = torch.stack(stats[-32:]).double().mean((0, 1)).cpu().tolist()
            print(
                seed,
                attack,
                sight,
                placement,
                step + 1,
                "time",
                round(avg[0] / n, 3),
                "parents",
                round(avg[2], 2),
                "lineages",
                round(avg[3], 2),
                "s",
                round(monotonic() - clock, 2),
                flush=True,
            )
    info = {
        "selection": asdict(config),
        "arena": asdict(arena),
        "seed": seed,
        "attack": attack,
        "sight": sight,
        "placement": placement,
        "device": str(device),
        "torch": str(torch.__version__),
        "family": family.cpu().tolist(),
        "columns": ["weight", "alive", "parents", "lineages", "paired"],
        "trajectory": torch.stack(stats).cpu().tolist(),
    }
    return weights.cpu(), info


def validate(w, info):
    spec = Selection(**info["selection"])
    cfg = Arena(**info["arena"])
    k = spec.groups * cfg.count
    if (
        cfg != spec.habitat(info["attack"])
        or info["sight"] not in SIGHT
        or info["placement"] not in PLACEMENT
        or w.shape
        != (spec.populations, k, AngularPolicy(cfg.rays, spec.hidden).dimensions)
        or not w.isfinite().all()
        or w.abs().max() > 4
    ):
        raise ValueError("Bad phenotype archive")
    log = torch.tensor(info["trajectory"])
    if log.shape != (spec.generations, spec.populations, 5):
        raise ValueError("Bad census size")
    totals, alive, chosen, lineage, close = log.unbind(-1)
    family = torch.tensor(info["family"])
    if (
        family.shape != (spec.populations, k)
        or family.min() < 0
        or family.max() >= k
        or not torch.equal(label_count(family), lineage[-1])
        or (lineage[1:] > lineage[:-1]).any()
        or lineage.min() < 1
        or (lineage > chosen).any()
        or chosen.max() > spec.groups
    ):
        raise ValueError("Impossible family history")
    if info["attack"] == "drift":
        if not ((totals == k) & (alive == -1)).all():
            raise ValueError("Unequal control weights")
    elif (
        totals.min() < k
        or totals.max() > k * spec.steps
        or alive.min() < 0
        or alive.max() > k
        or (totals < alive * spec.steps + k - alive).any()
    ):
        raise ValueError("Invalid survival")
    maximum = k * (cfg.count - 1)
    if (
        close.min() < 0
        or close.max() > maximum
        or (info["placement"] == "together" and close.min() != maximum)
    ):
        raise ValueError("Unmatched family placement")


def read(path):
    raw = load(path)
    if raw["format"] != "dispersal-1":
        raise ValueError("Unknown cohort archive")
    weights = decode(raw["genes"])["steering"]
    validate(weights, raw["info"])
    return weights, raw["info"]


def study(
    config,
    seeds,
    out,
    device,
    *,
    attacks=(*ATTACK, "drift"),
    sights=SIGHT,
    placements=PLACEMENT,
    resume=False,
):
    for seed in seeds:
        for attack in attacks:
            for sight in ("intact",) if attack == "drift" else sights:
                for placement in placements:
                    path = out / tag(attack, sight, placement, seed)
                    if resume and path.exists():
                        _, info = read(path)
                        if (
                            info["selection"] != asdict(config)
                            or tag(
                                info["attack"],
                                info["sight"],
                                info["placement"],
                                info["seed"],
                            )
                            != path.name
                        ):
                            raise ValueError("Incompatible population archive")
                        continue
                    weights, info = evolve(
                        config, seed, device, attack, sight, placement, verbose=True
                    )
                    validate(weights, info)
                    genes = encode({"steering": weights})
                    torch.testing.assert_close(
                        decode(genes)["steering"], weights, rtol=0, atol=0
                    )
                    save(path, {"format": "dispersal-1", "genes": genes, "info": info})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/dispersal"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument(
        "--attacks", nargs="+", choices=(*ATTACK, "drift"), default=(*ATTACK, "drift")
    )
    p.add_argument("--sights", nargs="+", choices=SIGHT, default=SIGHT)
    p.add_argument("--placements", nargs="+", choices=PLACEMENT, default=PLACEMENT)
    p.add_argument("--resume", action="store_true")
    for k in ("generations", "steps", "populations", "groups"):
        p.add_argument("--" + k, type=int, default=getattr(Selection, k))
    args = p.parse_args()
    torch.set_num_threads(2)
    cfg = Selection(
        populations=args.populations,
        groups=args.groups,
        generations=args.generations,
        steps=args.steps,
    )
    params = vars(args)
    for k in ("generations", "steps", "populations", "groups"):
        params.pop(k)
    study(cfg, **params)
