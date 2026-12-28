"""Test whether remembering recent motor commands can help a private learner."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import roaming as r
from alife.experiments.archive import load, save
from alife.neural.motor_history import HistoryRule, Practice
from alife.spatial import Box, Grid, circle, sphere

OUT = Path("runs/motor-history")
DEFAULT = r.Design(first=192101, steps=192)
RULE = HistoryRule()
BOOT = 192201
ARMS = ("learn", "frozen", "reverse", "late")
PRIMARY = "anchor.learn-frozen.lifetime"


@dataclass(frozen=True)
class Body:
    anchored: bool = True
    regrowth: float = 0.25
    transport: bool = False
    dim: int = 2

    @property
    def tips(self):
        return 4 if self.dim == 2 else 7

    @property
    def setting(self):
        return "anchor" if self.anchored else "stride"


BODIES = {
    "anchor": Body(),
    "stride": Body(anchored=False),
    "enough": Body(regrowth=0.50),
    "flow": Body(transport=True),
    "anchor3": Body(dim=3),
    "stride3": Body(dim=3, anchored=False),
}


def engine(model, arm, body, *, genome=None, gain_gene=None):
    if arm not in ARMS or body.dim not in (2, 3):
        raise ValueError("Unknown learning rule or body")
    grid = Grid(Box((8.0,) * body.dim, True), (8,) * body.dim)
    offsets = 1.2 * (circle if body.dim == 2 else sphere)(body.tips)
    scale = -12.0 if arm == "reverse" else 12.0
    controller = Practice(
        model,
        (scale, scale),
        RULE,
        late=arm == "late",
        learn=arm != "frozen",
        gain_gene=gain_gene,
    )
    shift = (1,) + (0,) * (body.dim - 1) if body.transport else ()
    return r.r.build(
        controller,
        genome=genome,
        grid=grid,
        offsets=offsets,
        meal=r.h.MEAL,
        anchored=body.anchored,
        regrowth=body.regrowth,
        stock_shift=shift,
    )


class Monitor:
    """Record private changes before acting and verify the feedback address."""

    def __init__(self):
        self.values = []

    def __call__(self, state, step):
        record = step.records["bodies"]
        pop = step.state.groups["bodies"]
        action = record.actions["intake"]
        if not torch.equal(
            pop.memory["commands"][..., 0][pop.alive], action[pop.alive]
        ):
            raise ValueError("Motor history did not follow the executed action")
        theta = record.signals["sensitivity"]
        if (theta.norm(dim=-1) > RULE.bound + 1e-5).any():
            raise ValueError("Private coefficient limit exceeded")
        self.values.append(theta.double().sum((0, 1)))


def inspect_weights(values, arm, counts, size):
    weights = torch.tensor(values, dtype=torch.double)
    before = torch.cat((torch.tensor([size], dtype=torch.double), counts[:-1, 0]))
    if (
        weights.shape != (len(before), RULE.depth)
        or not weights.isfinite().all()
        or (weights.norm(dim=-1) > (RULE.bound + 1e-5) * before).any()
        or weights[: (3 if arm == "late" else 2)].any()
        or (arm == "frozen" and weights.any())
    ):
        raise ValueError("Inconsistent change in private motor weights")
    return weights, before


def evaluate(sim, arm, body, design, *, saved=None):
    if saved is not None and len(saved) != design.batches:
        raise ValueError("Incomplete batch")
    rows, weights, commands = [], [], []
    direct = same_command = 0
    for i in range(design.batches):
        monitor = Monitor()
        trace = []
        active = []
        observations = r.sample(
            sim,
            body.setting,
            "immediate",
            design.first + i,
            design,
            regrowth=body.regrowth,
            transport=body.transport,
            monitor=monitor,
            trace=trace,
            active=active,
            saved=saved[i]["physical"] if saved is not None else None,
        )
        actions = r.decode(
            observations["commands"], design, body.setting, tips=body.tips
        )
        commands.append(actions[:2])
        counts = torch.tensor(observations["counts"], dtype=torch.double)
        totals = (
            torch.stack(monitor.values).tolist()
            if saved is None
            else saved[i]["weights"]
        )
        theta, before = inspect_weights(totals, arm, counts, design.worlds)
        weights.append(theta.sum(0))
        cells, amount, _, _ = (torch.stack(x) for x in zip(*trace, strict=True))
        repeated = (cells[1:] == cells[:-1]) & (amount[1:] > 0) & (amount[:-1] > 0)
        direct += int(repeated.sum())
        # The physical observer supplies the alive mask before each choice.
        present = torch.stack(active)
        if not torch.equal(present.double().sum((1, 2)), before):
            raise ValueError("Decisions after death")
        same_command += int(((actions[1:] == actions[:-1]) & present[1:]).sum())
        rows.append({"physical": observations, "weights": totals})
    metrics = r.inspect([row["physical"] for row in rows], body.setting, design)
    n = design.worlds * design.batches
    total = metrics["active"] * n
    metrics["early"] = metrics.pop("survival")[:48].sum().reshape(1)
    metrics["repeat_cell"] = torch.tensor([direct / n], dtype=torch.double)
    metrics["repeat_command"] = torch.tensor([same_command / n], dtype=torch.double)
    metrics["weights"] = torch.stack(weights).sum(0) / total
    return rows, torch.cat(commands, 1), metrics


def contrasts(data):
    if set(data) != set(ARMS):
        raise ValueError("Use all four private learning conditions")
    result = {}
    for body in BODIES:
        for k in data["learn"][body]:
            values = {arm: data[arm][body][k] for arm in ARMS}
            for arm in ARMS[1:]:
                values["learn-" + arm] = values["learn"] - values[arm]
            for arm, v in values.items():
                result[f"{body}.{arm}.{k}"] = v
    return result


def summarize(fits, *, repeats=32768):
    if set(fits) != set(r.SEEDS):
        raise ValueError("Need all fitted controllers")
    values = {k: torch.stack([fits[s][k] for s in r.SEEDS]) for k in fits[r.SEEDS[0]]}
    keys = list(values)
    estimates = {}
    for i in range(0, len(keys), 128):
        summary = paired_curves(
            {k: values[k][3:] for k in keys[i : i + 128]}, seed=BOOT, repeats=repeats
        )
        estimates.update(summary.pop("estimates"))
    return {
        "seeds": list(r.SEEDS),
        "development": list(r.SEEDS[:3]),
        "estimates": estimates,
        "fits": {k: v.tolist() for k, v in values.items()},
        **summary,
    }


def trial(root, out, seed, arm, design, *, audit=False, resume=False, reproduce=False):
    src = r.metadata(root, seed, "immediate", design)
    cfg = {
        k: src[k]
        for k in (
            "source",
            "training",
            "design",
            "meal",
            "noise",
            "reach",
            "side",
            "types",
            "features",
        )
    }
    cfg.update(
        arm=arm,
        rule=asdict(RULE),
        bodies={k: {**asdict(x), "tips": x.tips} for k, x in BODIES.items()},
    )
    path = out / f"{arm}-{seed}.json.gz"
    use = audit or reproduce or (resume and path.exists())
    model = r.h.read(root, "immediate", seed)
    if use:
        archive = load(path)
        if cfg != archive["settings"] or set(archive["records"]) != set(BODIES):
            raise ValueError("Changed training, body or learning settings")
    data, starts, records = {}, {}, {}
    for name, body in BODIES.items():
        sim = engine(model, arm, body)
        saved = archive["records"][name] if use and not reproduce else None
        records[name], starts[name], data[name] = evaluate(
            sim, arm, body, design, saved=saved
        )
    if use:
        if records != archive["records"]:
            raise ValueError("Trajectory or motor weights changed on replay")
    else:
        save(path, {"settings": cfg, "records": records})
    return data, starts


def study(
    out=OUT,
    *,
    root=r.ROOT,
    seeds=r.SEEDS,
    arms=ARMS,
    design=DEFAULT,
    repeats=32768,
    audit=False,
    resume=False,
    reproduce=False,
):
    if sum((audit, resume, reproduce)) > 1 or any(
        not a or set(a) - set(b) or len(a) != len(set(a))
        for a, b in ((seeds, r.SEEDS), (arms, ARMS))
    ):
        raise ValueError("Use distinct known conditions and one archive operation")
    fits = {}
    for seed in seeds:
        data = {}
        previous = None
        for arm in arms:
            t = monotonic()
            data[arm], first = trial(
                root,
                out,
                seed,
                arm,
                design,
                audit=audit,
                resume=resume,
                reproduce=reproduce,
            )
            if previous is not None and any(
                not torch.equal(first[k], previous[k]) for k in BODIES
            ):
                raise ValueError(
                    "Learning changed a decision before it received evidence"
                )
            previous = first
            print(
                seed,
                arm,
                *[f"{k}={data[arm][k]['lifetime'].item():.4f}" for k in BODIES],
                "seconds",
                round(monotonic() - t, 1),
                flush=True,
            )
        if set(arms) == set(ARMS):
            fits[seed] = contrasts(data)
            print(seed, PRIMARY, round(fits[seed][PRIMARY].item(), 5), flush=True)
    if set(fits) == set(r.SEEDS):
        result = summarize(fits, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != result:
                raise ValueError("Changed statistics")
        else:
            save(path, result)
    return fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=r.ROOT)
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=r.SEEDS, default=r.SEEDS
    )
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
