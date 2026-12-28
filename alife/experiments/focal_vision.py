"""Separate access to peer signals for one body and its companions."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.core import RandomStream, select
from alife.experiments import dispersal as exp
from alife.experiments.archive import load, save
from alife.experiments.evaluate_dispersal import Assay
from alife.experiments.group_tests import movement
from alife.habitats.pursuit import AngularEye

DESIGN = Assay(repeats=4, seed=106701, bootstrap_seed=106851)
PASSES = 12
CASES = ("all", "others", "alone", "none", "selected_masked")
GEOMETRY = (
    "polarization",
    "nearest_distance",
    "translation",
    "overlap_1pct",
    "overlap_10pct",
)


class SelectiveEye(AngularEye):
    """A physical surface still occludes what lies beyond it when its signal is blocked."""

    def __init__(self, arena, enabled):
        super().__init__(arena)
        self.register_buffer("enabled", enabled)

    def forward(self, state, group, rng):
        image = super().forward(state, group, rng)
        keep = self.enabled[..., None] | (image["material"].squeeze(-1) > 0.5)
        return {k: select(keep, v) for k, v in image.items()}


def assignment(seed, worlds, count):
    # Draw on CPU so the archive can be checked on a machine without CUDA.
    return (RandomStream(seed, "cpu", "focal").uniform(worlds) * count).long()


@torch.inference_mode()
def trial(weights, control, arena, hidden, test):
    index = assignment(test.seed, test.worlds, arena.count).to(weights.device)
    focal = torch.arange(arena.count, device=weights.device)[None] == index[:, None]
    values = {"focal": index}
    for case in CASES:
        members = control if case == "selected_masked" else weights
        eye = "occluded" if case in ("none", "selected_masked") else "intact"
        sim = exp.community(arena, members, hidden=hidden, eye=eye)
        if case in ("alone", "others"):
            enabled = focal if case == "alone" else ~focal
            sim.groups["cohort"].sensor = SelectiveEye(arena, enabled).to(
                weights.device
            )
        total, alive = exp.exposure(sim, test.worlds, test.seed, test.steps)
        values[case] = total - (~alive).long()
    geometry = movement(
        exp.community(replace(arena, threat=False), weights, hidden=hidden),
        test,
        diameter=arena.radius * 2,
    )
    values.update({k: geometry[k] for k in GEOMETRY})
    return values


def measure(root, attack, placement, block, device, design=DESIGN):
    seed = exp.SEEDS[block]
    sets = {}
    spec = None
    for sight in exp.SIGHT:
        name = exp.tag(attack, sight, placement, seed)
        w, info = exp.read(root / name)
        if (
            exp.tag(*(info[k] for k in ("attack", "sight", "placement", "seed")))
            != name
        ):
            raise ValueError("Wrong selected population")
        if spec is not None and info["selection"] != asdict(spec):
            raise ValueError("Incompatible selection protocols")
        spec = exp.Selection(**info["selection"])
        arena = replace(spec.habitat(attack), projection_steps=PASSES)
        sets[sight] = w.flatten(0, 1).unflatten(0, (-1, arena.count)).to(device)

    worlds = spec.populations * spec.groups
    trials = [
        trial(
            sets["intact"],
            sets["occluded"],
            arena,
            spec.hidden,
            design.make(worlds, block, i),
        )
        for i in range(design.repeats)
    ]
    return {
        "seed": seed,
        "selection": asdict(spec),
        "design": asdict(design),
        "attack": attack,
        "placement": placement,
        "passes": PASSES,
        "device": str(device),
        "torch": str(torch.__version__),
        "values": {k: torch.stack([t[k] for t in trials]).tolist() for k in trials[0]},
    }


def audit(data, attack, placement, block, spec=None, design=DESIGN):
    if (
        data["seed"],
        data["attack"],
        data["placement"],
        data["passes"],
        data["design"],
    ) != (exp.SEEDS[block], attack, placement, PASSES, asdict(design)) or data[
        "selection"
    ] != asdict(spec or exp.Selection()):
        raise ValueError("Different assay or population")
    cfg = exp.Selection(**data["selection"])
    p, m, n = cfg.populations, cfg.groups, cfg.habitat(attack).count
    values = data["values"]
    rep = design.repeats
    index = torch.stack(
        [assignment(design.make(p * m, block, i).seed, p * m, n) for i in range(rep)]
    )
    if not torch.equal(torch.tensor(values["focal"]), index):
        raise ValueError("Different focal assignment")

    def reduce(x):
        return x.double().view(rep, p, m).mean((0, 2))

    rows = {}
    for k in GEOMETRY:
        x = torch.tensor(values[k], dtype=torch.float64)
        if (
            x.shape != index.shape
            or not x.isfinite().all()
            or x.min() < 0
            or (k != "nearest_distance" and x.max() > 1.000001)
        ):
            raise ValueError("Invalid geometry")
        rows[k] = reduce(x)
    for k in CASES:
        x = torch.tensor(values[k])
        if (
            x.dtype != torch.long
            or x.shape != (*index.shape, n)
            or x.min() < 0
            or x.max() > design.steps
        ):
            raise ValueError("Invalid durations")
        for end in (cfg.steps, design.steps):
            if cfg.steps > design.steps:
                raise ValueError("Test must cover the selection horizon")
            ticks = x.clamp_max(end)
            focal = ticks.gather(2, index[..., None]).squeeze(-1)
            rows[f"{end}-{k}-focal"] = reduce(focal)
            rows[f"{end}-{k}-companions"] = reduce(ticks.sum(-1) - focal) / (n - 1)
            rows[f"{end}-{k}-group"] = reduce(ticks.sum(-1)) / n
    return rows


def summarize(rows, design=DESIGN, first=128):
    combined = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    effects = {}
    pairs = (
        ("all", "others"),
        ("alone", "none"),
        ("all", "alone"),
        ("others", "none"),
        ("all", "none"),
        ("all", "selected_masked"),
    )
    for end in (first, design.steps):
        for k in ("focal", "companions", "group"):
            for a, b in pairs:
                diff = combined[f"{end}-{a}-{k}"] - combined[f"{end}-{b}-{k}"]
                effects[f"{end}-{a}-minus-{b}-{k}"] = paired_estimate(
                    diff, seed=design.bootstrap_seed
                )
        interaction = (
            combined[f"{end}-all-focal"]
            - combined[f"{end}-others-focal"]
            - combined[f"{end}-alone-focal"]
            + combined[f"{end}-none-focal"]
        )
        effects[f"{end}-interaction"] = paired_estimate(
            interaction, seed=design.bootstrap_seed
        )
    return {
        "means": {k: float(v.mean()) for k, v in combined.items()},
        "effects": effects,
    }


def study(root, out, device, *, resume=False, verify=False):
    start = monotonic()
    report = {}
    for attack in exp.ATTACK:
        for placement in exp.PLACEMENT:
            key = f"{attack}-{placement}"
            rows = []
            for block, seed in enumerate(exp.SEEDS):
                path = out / f"{key}-{seed}.json.gz"
                cached = verify or (resume and path.exists())
                packet = (
                    load(path)
                    if cached
                    else measure(root, attack, placement, block, device)
                )
                rows.append(audit(packet, attack, placement, block))
                if not cached:
                    save(path, packet)
                print(key, seed, "seconds", round(monotonic() - start, 1), flush=True)
            report[key] = summarize(rows)
    path = out / "summary.json"
    if verify:
        if report != load(path):
            raise ValueError("Summary differs from the paired results")
    else:
        save(path, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("runs/dispersal"))
    p.add_argument("--out", type=Path, default=Path("runs/focal-vision"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out, args.device, resume=args.resume, verify=args.audit)
