"""Impose one motor trial and intervene on the meal perceived afterwards."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from alife.analysis.estimates import paired_curves
from alife.experiments import evaluate_bouts as e
from alife.experiments import transfer_choice as t
from alife.experiments.archive import load, save
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable

BOOT = 178551
OUT = Path("runs/transfer-choice/trial")
COURSE = e.Course(post=12)
ARMS = ("free", "trial", "substitute", "clear_pool", "clear_history")
COLUMNS = ("probability", "rough", "food", "reading")


class Intervention(nn.Module):
    """Use for one decision. The motor continues to see its real environment."""

    def __init__(self, rule, *, force=False, reading=None):
        super().__init__()
        self.rule = rule
        self.force = force
        self.reading = reading

    def initial(self, layout, options):
        return self.rule.initial(layout, options)

    def forward(self, memory, payoff, draw):
        value = payoff if self.reading is None else self.reading
        selected, updated, info = self.rule(memory, value, draw)
        if self.force:
            selected = torch.zeros_like(selected)
        return selected, updated, info


def remove(state, name):
    pop = state.groups[e.b.GROUP]
    key = "choice." + name
    channels = {**pop.memory, key: torch.zeros_like(pop.memory[key])}
    return replace(state, groups={e.b.GROUP: replace(pop, memory=channels)})


def measure(before, step):
    memory = step.state.groups[e.b.GROUP].memory
    return torch.cat(
        (
            e.measure(before, step),
            memory["choice.history"][:, 0, 0, -1, 1, None],
            memory["choice.pool"][:, 0].flatten(1),
        ),
        -1,
    )


def pack(trace, draws, cfg, *, forced=False):
    d = cfg.settings.duration
    readings = e.reduce_steps(trace[..., :6], draws, cfg, force_first=forced)
    features = trace[::d, :, 6:].double()
    return {
        "history": torch.stack(
            (
                readings[..., 0],
                readings[..., 1],
                readings[..., 2] * d,
                features[..., 0],
            ),
            -1,
        ).tolist(),
        "pools": features[..., 1:].mean(1).tolist(),
    }


@torch.inference_mode()
def evaluate(rule, bank, seed, cfg=COURSE):
    d = cfg.settings.duration
    if cfg.post < 2 or d < 2:
        raise ValueError("Need multiple steps in a bout and a subsequent choice")

    def operation(disk, policy):
        return Segment(
            e.b.build(
                bank[None], e.b.a.TRACKS[disk], cfg=cfg.settings, selector=policy
            ),
            measure,
        )

    smooth = operation("smooth", rule)
    rough = operation("rough", rule)
    start = smooth.engine.start(cfg.worlds, seed=seed)
    draws = DrawTable(
        (cfg.pre + cfg.post) * d, start.device, seed, signature(smooth.engine, start)
    )
    checkpoint, past = smooth(start, draws, cfg.pre * d)
    thresholds = draws.series[e.DRAW]
    later = thresholds[checkpoint.tick :]
    parts = {"past": pack(past, thresholds[: checkpoint.tick], cfg)}
    for k, origin in (
        ("free", checkpoint),
        ("clear_pool", remove(checkpoint, "pool")),
        ("clear_history", remove(checkpoint, "history")),
    ):
        _, raw = rough(origin, draws, d * cfg.post)
        parts[k] = pack(raw, later, cfg)

    def prescribe(disk, standard):
        first, one = operation(disk, Intervention(rule, force=True))(
            checkpoint, draws, 1
        )
        after, rest = standard(first, draws, d - 1)
        return after, torch.cat((one, rest))

    # Both reports below start from this very same physical and private state.
    shared, trial = prescribe("rough", rough)
    other, copy = prescribe("smooth", smooth)
    alt = other.groups[e.b.GROUP]
    replacement = (alt.memory["total"] + alt.body["intake"]) / (cfg.settings.unit * d)
    parts["donor"] = pack(copy, later[:d], cfg, forced=True)
    if not torch.equal(trial[0], copy[0]):
        raise ValueError("Disk work affected a measurement before the first movement")
    for k, policy in (
        ("trial", rule),
        ("substitute", Intervention(rule, reading=replacement)),
    ):
        first, one = operation("rough", policy)(shared, draws, 1)
        end, rest = rough(first, draws, (cfg.post - 1) * d - 1)
        if end.tick != draws.steps:
            raise ValueError("Incorrect resumption of the decision clock")
        parts[k] = pack(torch.cat((trial, one, rest)), later, cfg, forced=True)
    return parts


def read(row, n, cfg):
    h = torch.tensor(row["history"], dtype=torch.float64)
    m = torch.tensor(row["pools"], dtype=torch.float64)
    d = cfg.settings.duration
    bound = h.new_tensor(
        [1, 1, d * e.b.a.COVER.rate, e.b.a.COVER.rate / cfg.settings.unit]
    )
    if (
        h.shape != (n, cfg.worlds, len(COLUMNS))
        or m.shape != (n, 8)
        or not m.isfinite().all()
        or m.min() < 0
        or m.max() > 1
        or not h.isfinite().all()
        or h.min() < 0
        or (h > bound + 1e-6).any()
        or (h[..., 1] != h[..., 1].round()).any()
    ):
        raise ValueError(
            "Invalid individual choices, meals or concentration trajectories"
        )
    return h, m


def check_rule(rule, memory, x, pools):
    """Replay using only reported outcomes and the motor actually used."""
    for step, levels in zip(x, pools, strict=True):
        p, used, _, reading = step.unbind(-1)
        draw = torch.zeros_like(reading)[:, None].float()
        _, new, _ = rule(memory, reading.float()[:, None], draw)
        if not torch.equal(new["actor"].softmax(-1)[:, 0, 0], p.float()):
            raise ValueError(
                "Reported evidence fails to reproduce the next probability"
            )
        e.close(new["choice.pool"][:, 0].double().flatten(1).mean(0), levels)
        memory = {**new, "index": (1 - used).long()[:, None]}
    return memory


@torch.inference_mode()
def inspect(data, rule, cfg=COURSE):
    from alife.core import Layout

    if set(data) != {*ARMS, "donor", "past"}:
        raise ValueError("Missing interventions")
    layout = Layout(cfg.worlds, 1, torch.device("cpu"))
    initial = {**rule.initial(layout, 2), "index": layout.zeros(dtype=torch.long)}
    past, pools = read(data["past"], cfg.pre, cfg)
    scale = cfg.settings.duration * cfg.settings.unit
    e.close(past[0, :, 3], torch.zeros_like(past[0, :, 3]))
    e.close(past[1:, :, 3], past[:-1, :, 2] / scale, 3e-6)
    checkpoint = check_rule(rule, initial, past, pools)
    donor, m = read(data["donor"], 1, cfg)
    check_rule(rule, checkpoint, donor, m)
    trajectories = {}
    metrics = {"substitute.meal": float(donor[0, :, 2].mean())}
    actual = {}
    for k in ARMS:
        raw, levels = read(data[k], cfg.post, cfg)
        memory = checkpoint
        if k.startswith("clear_"):
            channel = "choice." + k.removeprefix("clear_")
            memory = {**checkpoint, channel: torch.zeros_like(checkpoint[channel])}
        check_rule(rule, memory, raw, levels)
        p, chosen, food, observed = raw.unbind(-1)
        needed = torch.cat((past[-1:, :, 2], food[:-1]), 0)
        if k == "substitute":
            needed[1] = donor[0, :, 2]
        e.close(observed, needed / scale, 3e-6)
        actual[k] = raw
        take = chosen.bool()
        never = ~take.any(0)
        first = torch.where(never, cfg.post, take.long().argmax(0))
        for name, v in (
            ("p0", p[0]),
            ("p1", p[1]),
            ("end", p[-1]),
            ("again", chosen[1]),
            ("never", never),
            ("wait", first),
            ("late", food[1:].sum(0)),
            ("total", food.sum(0)),
        ):
            metrics[k + "." + name] = float(v.double().mean())
        trajectories[k] = raw.mean(1).tolist()
    trial, sub = actual["trial"], actual["substitute"]
    if (
        not torch.equal(trial[0], sub[0])
        or not torch.equal(donor[0, :, :2], trial[0, :, :2])
        or not torch.equal(donor[0, :, 3], trial[0, :, 3])
        or not (trial[0, :, 1] == 1).all()
        or not torch.equal(trial[0, :, 0], actual["free"][0, :, 0])
    ):
        raise ValueError("Different histories before the report")
    metrics["trial.meal"] = float(trial[0, :, 2].mean())
    delta = trial[1, :, 0] - sub[1, :, 0]
    metrics["higher"] = float((delta > 0).double().mean())
    metrics["lower"] = float((delta < 0).double().mean())
    for a, b in (
        ("trial", "substitute"),
        ("trial", "free"),
        ("clear_pool", "free"),
        ("clear_history", "free"),
    ):
        for name in ("p0", "p1", "end", "again", "never", "wait", "late", "total"):
            metrics[f"{a}-{b}.{name}"] = (
                metrics[a + "." + name] - metrics[b + "." + name]
            )
    return {"metrics": metrics, "trajectories": trajectories}


def summary(rows, *, repeats=32768):
    if set(rows) != set(t.SEEDS):
        raise ValueError("Use all matched pairs")
    fits = [rows[s] for s in t.SEEDS[2:]]
    metrics = {
        k: torch.tensor([[r["metrics"][k]] for r in fits], dtype=torch.float64)
        for k in fits[0]["metrics"]
    }
    curves = {
        k: torch.tensor([r["trajectories"][k] for r in fits], dtype=torch.float64)
        .mean(0)
        .tolist()
        for k in ARMS
    }
    return {
        "seeds": list(t.SEEDS),
        "followup": list(t.SEEDS[2:]),
        "fits": {str(k): v for k, v in rows.items()},
        "trajectories": curves,
        "means": {k: float(v.mean()) for k, v in metrics.items()},
        "intervals": paired_curves(metrics, seed=BOOT, repeats=repeats),
    }


def study(
    out=OUT,
    root=t.ROOT,
    *,
    motors=e.b.SOURCE,
    seeds=t.SEEDS,
    fit=t.DEFAULT,
    cfg=COURSE,
    resume=False,
    audit=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or set(seeds) - set(t.SEEDS)
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Use distinct training seeds and a single mode")
    rows = {}
    for seed in seeds:
        t0 = monotonic()
        pair = e.b.a.SEEDS[t.SEEDS.index(seed)]
        rule = t.read(root, seed, "pool", fit=fit)
        bank = e.b.bank(pair, motors)
        settings = {
            "config": asdict(cfg),
            "fit": seed,
            "seed": seed + 400,
            "pair": pair,
            "columns": list(COLUMNS),
            "rule": {k: v.tolist() for k, v in rule.state_dict().items()},
            "choice": asdict(rule.spec),
            "motor": bank.tolist(),
            "surface": asdict(e.b.a.COVER),
            "ground": asdict(e.b.a.GROUND),
            "disks": {k: asdict(v) for k, v in e.b.a.TRACKS.items()},
        }
        path = out / f"trial-{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            record = load(path)
            if record["settings"] != settings:
                raise ValueError("Changed protocol, weights or surfaces")
            results = record["results"]
        if not reuse or reproduce:
            results = evaluate(rule, bank, seed + 400, cfg)
            if reproduce and record["results"] != results:
                raise ValueError("Changed intervention or choices")
        rows[seed] = inspect(results, rule, cfg)
        if not reuse:
            save(
                path,
                {
                    "settings": settings,
                    "results": results,
                    "torch": str(torch.__version__),
                    "device": "cpu",
                },
            )
        v = rows[seed]["metrics"]
        print(
            seed,
            *(
                f"{k}={v[k]:.4f}"
                for k in (
                    "free.never",
                    "free.p0",
                    "trial.p1",
                    "substitute.p1",
                    "trial-substitute.late",
                    "trial-free.late",
                    "clear_pool.never",
                    "clear_history.never",
                )
            ),
            "seconds",
            round(monotonic() - t0, 1),
            flush=True,
        )
    if set(rows) == set(t.SEEDS):
        estimates = summary(rows, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != estimates:
                raise ValueError("Incorrect paired comparisons")
        else:
            save(path, estimates)
        return estimates
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--root", type=Path, default=t.ROOT)
    p.add_argument("--motors", type=Path, default=e.b.SOURCE)
    p.add_argument("--seeds", type=int, nargs="+", default=t.SEEDS)
    mode = p.add_mutually_exclusive_group()
    for flag in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
