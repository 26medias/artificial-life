"""Select the separation of two inherited feeding arms on matched fresh shores."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from alife.core import FounderGenome, Genome, RandomStream, Trait
from alife.core.generations import offspring
from alife.experiments import roaming as r
from alife.experiments.archive import load, save
from alife.habitats import roaming as habitat
from alife.spatial import circle

OUT = Path("runs/angles")
ANGLES = (45, 90, 135, 180)
DEVELOPMENT = r.SEEDS[:2]
FOLLOW = r.SEEDS[2:]
# Regrowth, anchoring, resource transport, memory access.
TREATMENTS = {
    "quarter": (0.25, False, False, True),
    "eighth": (0.125, False, False, True),
    "drift": (0.125, False, True, True),
    "rooted": (0.125, True, False, True),
    "hidden": (0.125, False, False, False),
}


@dataclass(frozen=True)
class Design:
    populations: int = 16
    size: int = 64
    transitions: int = 24
    steps: int = 48
    mutation: float = 0.04
    founders: int = 337099
    first: int = 337101
    birth: int = 337199
    evaluation: int = 337201
    fresh: int = 2048

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (
                    self.populations,
                    self.size,
                    self.transitions,
                    self.steps,
                    self.fresh,
                )
            )
            or self.size % 4
            or self.size > 256
            or self.steps > 255
            or not 0 <= self.mutation <= 1
        ):
            raise ValueError(
                "Use whole cohorts with an equal number of the four angles"
            )


DEFAULT = Design()


class Joint(Genome):
    """The child can change to any of the other three angles with equal chance."""

    def __init__(self, mutation):
        super().__init__(angle=Trait(1.5, low=0, high=3))
        self.mutation = mutation

    def inherit(self, parents, rng):
        old = parents["angle"]
        mutate = rng.fork("change").uniform(*old.shape) < self.mutation
        delta = 1 + (rng.fork("other").uniform(*old.shape) * 3).long()
        return {"angle": (old + delta * mutate) % 4}


class Pair(habitat.Reach):
    def __init__(self, anchored):
        offsets = circle(8) * 1.2
        super().__init__(offsets[:2], habitat.DEFAULT_MEAL.food, anchored=anchored)
        self.register_buffer("locations", offsets[[[0, i] for i in range(1, 5)], :])

    def develop(self, layout, placement, genes, rng):
        body = super().develop(layout, placement, genes, rng)
        body["offsets"] = self.locations[genes["angle"]]
        return body


def founders(cfg=DEFAULT):
    shuffle = RandomStream(cfg.founders, "cpu", "founders").uniform(
        cfg.populations, cfg.size
    )
    return shuffle.argsort(-1) % 4


def reproduce(angles, weights, t, cfg=DEFAULT):
    if angles.shape != (cfg.populations, cfg.size) or weights.shape != angles.shape:
        raise ValueError("Keep every family in its own population")
    rng = RandomStream(cfg.birth, "cpu", "birth", str(t))
    genes, parents = offspring(
        {"angle": angles}, Joint(cfg.mutation), weights.float(), rng=rng
    )
    return genes["angle"], parents


def neutral(cfg=DEFAULT):
    a = founders(cfg)
    out = []
    for t in range(cfg.transitions):
        children, parents = reproduce(a, torch.ones_like(a), t, cfg)
        out.append({"angle": r.encode(a), "parent": r.encode(parents)})
        a = children
    return {"generations": out, "final": r.encode(a)}


def engine(model, kind, angles, cfg=DEFAULT):
    growth, anchor, drift, recall = TREATMENTS[kind]
    genome = FounderGenome(Joint(cfg.mutation), {"angle": angles.reshape(-1, 1)})
    sim = habitat.build(
        model if recall else r.Blocked(model),
        genome=genome,
        offsets=circle(8)[:2] * 1.2,
        regrowth=growth,
        anchored=anchor,
        stock_shift=(1, 0) if drift else (),
    )
    sim.groups["bodies"].body = Pair(anchor)
    return sim


@torch.inference_mode()
def live(model, kind, angles, seed, cfg=DEFAULT, *, saved=None):
    """Reconstruct the field independently. Only commands are needed for replay."""
    sim = engine(model, kind, angles, cfg)
    growth, anchor, drift, recall = TREATMENTS[kind]
    state = sim.start(angles.numel(), seed=seed)
    setting = "anchor" if anchor else "stride"
    observer = r.Observer(
        state,
        setting,
        "immediate" if recall else "immediate_blocked",
        regrowth=growth,
        transport=drift,
    )
    if saved is not None:
        commands = r.decode(
            saved["commands"],
            r.Design(angles.numel(), 1, cfg.steps, seed),
            setting,
            tips=2,
        )
    life = torch.zeros_like(observer.active, dtype=torch.long)
    recent = torch.full_like(life, -1)
    prior = torch.full_like(life, -1)
    eligible = torch.zeros_like(life)
    returns = torch.zeros_like(life)
    tape = []
    for t in range(cfg.steps):
        life += observer.active
        if saved is None:
            step = sim(state)
            act = step.records["bodies"].actions["intake"]
            state = step.state
        else:
            act = commands[t]
            step = None
        tape.append(act)
        site, amount, _, _ = observer.step(act, step)
        meal = amount > 0
        eligible += meal & (prior >= 0)
        returns += meal & (prior == site)
        prior = torch.where(meal, recent, prior)
        recent = torch.where(meal, site, recent)
    counts = torch.stack(observer.log)
    result = {
        "commands": r.encode(torch.stack(tape)),
        "steps": r.encode(life),
        "survivors": r.encode(observer.active),
        "deaths": counts[:, 4:].sum(0).long().tolist(),
        "eligible": int(eligible.sum()),
        "returns": int(returns.sum()),
    }
    if int(life.sum()) != angles.numel() + int(counts[:-1, 0].sum()):
        raise ValueError("Invalid lifetime totals")
    if saved is not None and result != saved:
        raise ValueError("Replay diverged from saved lives")
    return result, life.view_as(angles)


def lineages(model, kind, cfg=DEFAULT, *, saved=None):
    a = founders(cfg)
    history = []
    for t in range(cfg.transitions):
        prior = saved["generations"][t]["lives"] if saved else None
        lives, span = live(model, kind, a, cfg.first + t, cfg, saved=prior)
        children, parents = reproduce(a, span, t, cfg)
        history.append(
            {"angle": r.encode(a), "lives": lives, "parent": r.encode(parents)}
        )
        a = children
    fresh = []
    for j in range(4):
        cohort = torch.full((cfg.fresh, 1), j, dtype=torch.long)
        row, _ = live(
            model,
            kind,
            cohort,
            cfg.evaluation,
            cfg,
            saved=saved["fresh"][j] if saved else None,
        )
        fresh.append(row)
    data = {"generations": history, "final": r.encode(a), "fresh": fresh}
    if saved is not None and data != saved:
        raise ValueError(
            "Parents, inherited angle or measurements changed during replay"
        )
    return data, a


def metadata(n, cfg):
    path = r.ROOT / f"immediate-{n}.json.gz"
    return {
        "network": n,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "settings": asdict(cfg),
    }


def trial(n, root=OUT, cfg=DEFAULT, mode="run"):
    if n not in r.SEEDS or mode not in ("run", "replay", "repeat"):
        raise ValueError("Unknown training run or mode")
    path = root / "generations" / f"{n}.json.gz"
    header = metadata(n, cfg)
    old = load(path) if mode != "run" else None
    if old is not None and any(old[k] != v for k, v in header.items()):
        raise ValueError("Settings or source mismatch")
    model = r.h.read(r.ROOT, "immediate", n)
    data = {**header, "populations": {}}
    for kind in TREATMENTS:
        record, final = lineages(
            model,
            kind,
            cfg,
            saved=old["populations"][kind] if mode == "replay" else None,
        )
        data["populations"][kind] = record
        print(
            n, kind, "final", final.flatten().bincount(minlength=4).tolist(), flush=True
        )
    if mode == "run":
        save(path, data)
    elif data != old:
        raise ValueError("Trial failed to repeat")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, nargs="+", default=r.SEEDS, choices=r.SEEDS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--mode", default="run", choices=("run", "replay", "repeat"))
    torch.set_num_threads(1)
    args = p.parse_args()
    for n in args.seed:
        trial(n, args.out, mode=args.mode)
