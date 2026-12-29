"""Choose a material supply for sustained births with the original moving learner."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.nursery import Census
from alife.experiments import risk as r
from alife.experiments.archive import load, save
from alife.experiments.visual_trials import POLICIES
from alife.habitats import nursery as h
from alife.learning.segments import rollout

OUT = Path("runs/disposition/calibration")
SOURCES = (48, 64, 80, 96, 112, 144)


@dataclass(frozen=True)
class Design:
    worlds: int = 48
    founders: int = 12
    capacity: int = 16
    ticks: tuple[int, ...] = (64, 256, 512, 1024, 2048)
    block: int = 32

    def __post_init__(self):
        if (
            not self.ticks
            or self.founders > self.capacity
            or any(
                type(x) is not int or x < 1
                for x in (
                    self.worlds,
                    self.founders,
                    self.capacity,
                    self.block,
                    *self.ticks,
                )
            )
            or tuple(sorted(set(self.ticks))) != self.ticks
            or any(t % self.block for t in self.ticks)
        ):
            raise ValueError("Use valid occupancy and checkpoints at block boundaries")


PILOT = Design()


def settings(policy, seed, cfg, design, policies, root):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return {
        "policy": policy,
        "seed": seed,
        "scene": asdict(cfg),
        "law": asdict(h.LAW),
        "design": {**asdict(design), "ticks": list(design.ticks)},
        "controller": digest(policies / f"buffered-{policy}.json.gz"),
        "encoder": digest(root / f"history-{policy - 38000}.json.gz"),
    }


@torch.inference_mode()
def calibration(model, seed, census, design, *, capture=0):
    sim = h.build(
        model,
        cfg=census.scene,
        law=census.law,
        founders=census.founders,
        capacity=census.capacity,
    )
    sim.to(next(model.parameters()).device)
    start = sim.start(design.worlds, seed=seed)
    rows = [
        census.snapshot(state, totals)
        for state, totals in rollout(
            sim,
            start,
            design.ticks,
            census.measure,
            block=design.block,
            capture=capture,
        )
    ]
    return census.pack(rows)


def describe(x):
    return {
        "occupied": (x["size"] > 0).sum(-1).tolist(),
        "mean_size": x["size"].double().mean(-1).tolist(),
        "median_births": torch.quantile(
            x["births"].double(), 0.5, dim=-1, interpolation="midpoint"
        ).tolist(),
    }


def choose(rows, worlds):
    return min(
        (
            int(k)
            for k, v in rows.items()
            if v["occupied"][-1] * 4 >= 3 * worlds and v["median_births"][-1] >= 120
        ),
        default=None,
    )


def study(
    out=OUT,
    *,
    policy=r.SEEDS[0],
    seed=257001,
    birth_at=h.SCENE.life.birth_at,
    policies=POLICIES,
    root=r.ROOT,
    design=PILOT,
    sources=SOURCES,
    device="cpu",
    capture=0,
    resume=False,
    reproduce=False,
    audit=False,
):
    if (
        sum((resume, reproduce, audit)) > 1
        or not sources
        or len(set(sources)) != len(sources)
    ):
        raise ValueError("Use one study mode and distinct supplies")
    model = r.read(policies, "buffered", policy, root=root).to(device)
    rows = {}
    for number in sources:
        started = monotonic()
        cfg = replace(
            h.SCENE, surfaces=number, life=replace(h.SCENE.life, birth_at=birth_at)
        )
        meta = settings(policy, seed, cfg, design, policies, root)
        census = Census(cfg, h.LAW, design.founders, design.capacity)
        path = out / f"{number}.json.gz"
        read = audit or reproduce or (resume and path.exists())
        if read:
            record = load(path)
            if record["settings"] != meta:
                raise ValueError("Calibration setup changed")
            data = record["census"]
        if not read or reproduce:
            new = calibration(model, seed, census, design, capture=capture)
            if reproduce and new != data:
                raise ValueError("Calibration history changed")
            data = new
        counts = census.inspect(data, design.ticks, design.worlds)
        row = describe(counts)
        if not read:
            save(
                path,
                {
                    "settings": meta,
                    "census": data,
                    "device": str(device),
                    "capture": capture,
                    "torch": str(torch.__version__),
                },
            )
        rows[str(number)] = row
        print(
            number,
            row["occupied"],
            row["median_births"],
            "seconds",
            round(monotonic() - started, 1),
            flush=True,
        )

    summary = {
        "ticks": list(design.ticks),
        "worlds": design.worlds,
        "estimates": rows,
        "chosen": choose(rows, design.worlds),
    }
    path = out / "summary.json"
    if audit or reproduce:
        if load(path) != summary:
            raise ValueError("Calibration summary changed")
    else:
        save(path, summary)
    print("selected", summary["chosen"], flush=True)
    return summary


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--policies", type=Path, default=POLICIES)
    cli.add_argument("--root", type=Path, default=r.ROOT)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--capture", type=int, default=0)
    modes = cli.add_mutually_exclusive_group()
    for key in ("resume", "reproduce", "audit"):
        modes.add_argument("--" + key, action="store_true")
    return cli


if __name__ == "__main__":
    torch.set_num_threads(2)
    cli = parser(__doc__)
    cli.add_argument("--birth-at", type=int, default=h.SCENE.life.birth_at)
    args = cli.parse_args()
    if args.birth_at != h.SCENE.life.birth_at and args.out == OUT:
        args.out = OUT.with_name(f"threshold-{args.birth_at}")
    study(**vars(args))
