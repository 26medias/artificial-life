"""Do ordinary outcomes announce the need to try another motor?"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from alife.analysis.departure import first_departure
from alife.analysis.estimates import paired_curves
from alife.core import Layout
from alife.experiments import bouts as b
from alife.experiments import transfer_choice as t
from alife.experiments.archive import load, save
from alife.habitats.inlets import Inlets, rooted
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable
from alife.neural.sites import categorical

FLOW = replace(t.FLOW, hazard=0.0)
OUT = Path("runs/departure")
ROOT = Path("results/transfer-choice/policies")
BOOT = 178801
CASES = ("flow", "stop", "start")
RULES = ("pool", "direct", "half", "late")
FUTURES = ("same", "change")


@dataclass(frozen=True)
class Design:
    worlds: int = 256
    pre: int = 20
    post: int = 60
    check: int = 12
    settings: b.Settings = b.Settings()

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n < 1
                for n in (
                    self.worlds,
                    self.pre,
                    self.post,
                    self.check,
                    self.settings.duration,
                )
            )
            or self.check > self.post
        ):
            raise ValueError("Need a past and a future covering every free decision")


DEFAULT = Design()


class Hold(nn.Module):
    """Use the original neural update but override the executed option."""

    def __init__(self, rule, option):
        super().__init__()
        self.rule = rule
        self.register_buffer("option", option)

    def initial(self, layout, options):
        return self.rule.initial(layout, options)

    def forward(self, memory, payoff, draw):
        _, updated, signals = self.rule(memory, payoff, draw)
        return self.option, updated, signals


def conditions(case, design):
    if case not in CASES:
        raise ValueError("Unknown physical change")
    if case == "flow":
        return Inlets.name, FLOW.bands, 1, 1.0, 4.45
    cfg = design.settings
    return b.GROUP, 2, cfg.duration, cfg.unit, cfg.duration * b.a.COVER.rate


def build(rule, bank, case, design, change=False):
    if case == "flow":
        return rooted(rule, FLOW)
    old = 0 if case == "stop" else 1
    disk = ("rough", "smooth")[old ^ int(change)]
    return b.build(bank[None], b.a.TRACKS[disk], cfg=design.settings, selector=rule)


def reference(case, checkpoint):
    if case == "flow":
        return checkpoint.fields["usable"].clone()
    old = 0 if case == "stop" else 1
    return torch.full((checkpoint.worlds, 1), old, dtype=torch.long)


def future(case, state, change):
    if case != "flow" or not change:
        return state
    fields = state.fields
    return replace(
        state, fields={**fields, "usable": (fields["usable"] + 1) % FLOW.bands}
    )


def measure(before, step):
    name = next(iter(step.records))
    r = step.records[name]
    s = r.signals
    return torch.cat(
        (
            s["probability"],
            torch.stack(
                (
                    s["index"],
                    s["payoff"],
                    r.events["received"],
                    s["boundary"],
                    r.actions["open" if name == Inlets.name else "turn"],
                ),
                -1,
            ),
        ),
        -1,
    )[:, 0]


def collapse(trace, duration):
    """One row per decision. Include the exact reported mean and the actual meal."""
    rows = trace.unflatten(0, (-1, duration))
    if (
        (rows[:, 0, :, -2] != 1).any()
        or rows[:, 1:, :, -2].any()
        or rows[:, 1:, :, -4].any()
        or not torch.equal(
            rows[..., :-4], rows[:, :1, ..., :-4].expand_as(rows[..., :-4])
        )
    ):
        raise ValueError("Unexpected option, preference or credit within a bout")
    meal = rows[..., -3].double().sum(1)
    return torch.cat((rows[:, 0, :, :-3].double(), meal[..., None]), -1)


def compare(locked, free, draws, option, duration):
    """Check every actual motor command and meal before first departure."""
    n = len(free) // duration
    held = collapse(locked[: len(free)], duration)
    actual = collapse(free, duration)
    stats = first_departure(held[..., :-3].float(), option, draws[:n])
    before = torch.arange(1, n + 1)[:, None] < stats.first
    if not torch.equal(
        locked[: len(free)][before.repeat_interleave(duration, 0)],
        free[before.repeat_interleave(duration, 0)],
    ):
        raise ValueError("A free trajectory diverged before the predicted departure")
    return actual


def prepare(rule, bank, case, seed, design):
    group, _, d, _, _ = conditions(case, design)
    index = seed + (500 if case == "flow" else 600)
    engine = build(rule, bank, case, design)
    initial = engine.start(design.worlds, seed=index)
    draws = DrawTable(
        d * (design.pre + design.post),
        initial.device,
        index,
        signature(engine, initial),
    )
    key = (("populations", group, "controller", "selection"), 0)
    return engine, initial, draws, draws.series[key][::d, :, 0]


@torch.inference_mode()
def evaluate(rule, bank, case, seed, design=DEFAULT):
    _, _, d, _, _ = conditions(case, design)
    engine, initial, draws, u = prepare(rule, bank, case, seed, design)
    state, past = Segment(engine, measure)(initial, draws, d * design.pre)
    ref = reference(case, state)
    fixed = Hold(rule, ref)
    result = {"reference": ref[:, 0].tolist(), "past": collapse(past, d).tolist()}

    def run(policy, steps, change):
        origin = future(case, state, change)
        sim = build(policy, bank, case, design, change)
        return Segment(sim, measure)(origin, draws, d * steps)[1]

    for name in FUTURES:
        change = name == "change"
        locked = run(fixed, design.post, change)
        free = run(rule, design.check, change)
        observed = compare(locked, free, u[design.pre :], ref[:, 0], d)
        result[name] = {
            "locked": collapse(locked, d).tolist(),
            "free": observed.tolist(),
        }
    return result


def read_rows(data, steps, worlds, n, limit, denom):
    x = torch.tensor(data, dtype=torch.float64)
    if x.shape != (steps, worlds, n + 3) or not x.isfinite().all() or x.min() < 0:
        raise ValueError("Expected complete, nonnegative option histories")
    index = x[..., -3]
    if (
        (x[..., :n] > 1).any()
        or (x[..., :n].sum(-1) - 1).abs().max() > 1e-6
        or (index >= n).any()
        or not torch.equal(index, index.round())
        or (x[..., -2] > limit / denom + 2e-6).any()
        or (x[..., -1] > limit + 2e-6).any()
    ):
        raise ValueError("Invalid index, distribution, report or meal")
    return x


def stream(rule, x, half_from=None):
    """Condition on a sequence of actions. Draws here never enter private state."""
    _, worlds, width = x.shape
    n = width - 3
    layout = Layout(worlds, 1, x.device)
    private = {**rule.initial(layout, n), "index": layout.zeros(dtype=torch.long)}
    probabilities = []
    for i, row in enumerate(x):
        signal = row[:, None, -2].float()
        if half_from is not None and i >= half_from:
            signal = signal * 0.5
        _, updated, _ = rule(private, signal, layout.zeros())
        probabilities.append(updated["actor"].softmax(-1)[:, 0])
        private = {**updated, "index": row[:, None, -3].long()}
    return torch.stack(probabilities)


def verify_history(rule, x, denom, draws):
    p = x[..., :-3].float()
    if (
        x[0, :, -2].any()
        or not torch.allclose(x[1:, :, -2], x[:-1, :, -1] / denom, rtol=2e-6, atol=1e-6)
        or not torch.equal(
            categorical(p[: len(draws)], draws), x[: len(draws), :, -3].long()
        )
        or not torch.equal(stream(rule, x), p)
    ):
        raise ValueError("Actions or probabilities disagree with the recorded history")


def check_free(held, free, option, draws):
    n = len(free)
    prediction = first_departure(held[:n, :, :-3].float(), option, draws[:n])
    first = (free[..., -3] == option).long().cumprod(0).sum(0) + 1
    time = torch.arange(1, n + 1)[:, None]
    before = time < first
    through = time <= first
    if (
        not torch.equal(prediction.first, first)
        or not torch.equal(held[:n][before], free[before])
        or not torch.equal(held[:n, :, :-3][through], free[..., :-3][through])
        or not torch.equal(held[:n, :, -2][through], free[..., -2][through])
    ):
        raise ValueError(
            "Free choices do not match the reference path through departure"
        )
    return first


@torch.inference_mode()
def inspect(record, rules, bank, case, seed, design=DEFAULT):
    _, n, d, unit, limit = conditions(case, design)
    pre, w = design.pre, design.worlds
    denom = unit * d
    if set(record) != {"past", "reference", *FUTURES}:
        raise ValueError("Missing the past or a future")
    _, initial, _, draws = prepare(rules["pool"], bank, case, seed, design)
    option = torch.tensor(record["reference"])
    if option.dtype != torch.long or not torch.equal(
        option, reference(case, initial)[:, 0]
    ):
        raise ValueError("Unexpected reference motor")
    past = read_rows(record["past"], pre, w, n, limit, denom)
    futures = {}
    observed = {}
    for name in FUTURES:
        branch = record[name]
        if set(branch) != {"locked", "free"}:
            raise ValueError("Need a controlled and a free branch")
        locked = read_rows(branch["locked"], design.post, w, n, limit, denom)
        free = read_rows(branch["free"], design.check, w, n, limit, denom)
        if not (locked[..., -3] == option).all():
            raise ValueError("The controlled branch switched motors")
        full = torch.cat((past, locked))
        verify_history(rules["pool"], full, denom, draws[:pre])
        verify_history(
            rules["pool"], torch.cat((past, free)), denom, draws[: pre + design.check]
        )
        observed[name] = check_free(locked, free, option, draws[pre:])
        futures[name] = full

    def mean(x):
        return x.double().mean(1).tolist()

    def ever(x):
        return mean(x.long().cummax(0).values)

    reading = futures["change"][pre:, :, -2] - futures["same"][pre:, :, -2]
    if reading[0].any():
        raise ValueError("First decision received information about the future")
    report = {
        "evidence": ever(reading != 0),
        "reading_over_01": ever(reading.abs() > 0.01),
        "absolute_reading": mean(reading.abs()),
        "reading": mean(reading),
    }
    for key in RULES:
        when = {"half": 0, "late": pre + 1}.get(key)
        result = {}
        for name, x in futures.items():
            if key == "pool":
                p = x[pre:, :, :n].float()
            else:
                policy = rules["direct" if key == "direct" else "pool"]
                p = stream(policy, x, when)[pre:]
            stat = first_departure(p, option)
            result[name] = stat
            report[key + "." + name] = mean(stat.cumulative)
        a, c = result["same"], result["change"]
        delta = c.cumulative - a.cumulative
        report[key + ".effect"] = mean(delta)
        report[key + ".absolute"] = mean(delta.abs())
        report[key + ".different"] = ever(a.stay != c.stay)
        report[key + ".over_01"] = ever((a.stay - c.stay).abs() > 0.01)
        if not torch.equal(a.stay[0], c.stay[0]):
            raise ValueError("First option distribution differs before exposure")
    for name, first in observed.items():
        report["observed." + name] = mean(
            torch.arange(1, design.check + 1)[:, None] >= first
        )
    return report


def summarize(fits, design=DEFAULT, *, repeats=32768):
    if set(fits) != set(t.SEEDS):
        raise ValueError("Need every fit")
    means = {}
    estimates = {}
    # Keep the same resamples across cases. Only the checkpoint contrasts
    # enter the bootstrap. Each per-fit curve remains in the report.
    for case in CASES:
        for key in fits[t.SEEDS[0]][case]:
            name = case + "." + key
            x = torch.tensor(
                [fits[i][case][key] for i in t.SEEDS[1:]], dtype=torch.float64
            )
            means[name] = x.mean(0).tolist()
            estimates[name] = x[:, [design.check - 1]]
            if x.shape[1] == design.post and design.post != design.check:
                estimates[name] = x[:, [design.check - 1, -1]]
    return {
        "seeds": list(t.SEEDS),
        "followup": list(t.SEEDS[1:]),
        "endpoints": list(dict.fromkeys((design.check, design.post))),
        "fits": {str(i): fits[i] for i in t.SEEDS},
        "means": means,
        "intervals": paired_curves(estimates, seed=BOOT, repeats=repeats),
    }


def settings(rules, bank, case, seed, design, fit):
    return {
        "case": case,
        "seed": seed,
        "world_seed": seed + (500 if case == "flow" else 600),
        "design": asdict(design),
        "fit": asdict(fit),
        "flow": asdict(FLOW),
        "tracks": {k: asdict(v) for k, v in b.a.TRACKS.items()},
        "cover": asdict(b.a.COVER),
        "ground": asdict(b.a.GROUND),
        "motors": bank.tolist(),
        "selectors": {
            k: {key: v.tolist() for key, v in m.state_dict().items()}
            for k, m in rules.items()
        },
        "columns": ["option probabilities", "executed index", "report", "actual meal"],
    }


def study(
    out=OUT,
    *,
    seeds=t.SEEDS,
    root=ROOT,
    motors=b.SOURCE,
    design=DEFAULT,
    fit=t.DEFAULT,
    resume=False,
    audit=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or set(seeds) - set(t.SEEDS)
        or len(seeds) != len(set(seeds))
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Choose distinct starting fits and one run mode")
    fits = {}
    for seed in seeds:
        pair = b.a.SEEDS[t.SEEDS.index(seed)]
        rules = {k: t.read(root, seed, k, fit=fit) for k in t.MODES}
        bank = b.bank(pair, motors)
        fits[seed] = {}
        for case in CASES:
            start = monotonic()
            meta = settings(rules, bank, case, seed, design, fit)
            path = out / f"{case}-{seed}.json.gz"
            reuse = audit or reproduce or (resume and path.exists())
            if reuse:
                saved = load(path)
                if meta != saved["settings"]:
                    raise ValueError("Changed rule, body or test conditions")
                record = saved["results"]
            if not reuse or reproduce:
                data = evaluate(rules["pool"], bank, case, seed, design)
                if reproduce and data != record:
                    raise ValueError("Changed first departure history")
                record = data
            stats = inspect(record, rules, bank, case, seed, design)
            if not reuse:
                save(
                    path,
                    {
                        "settings": meta,
                        "torch": str(torch.__version__),
                        "device": "cpu",
                        "results": record,
                    },
                )
            fits[seed][case] = stats
            print(
                seed,
                case,
                *(
                    f"{k}={stats[k][design.check - 1]:.5f}"
                    for k in (
                        "evidence",
                        "reading_over_01",
                        "pool.same",
                        "pool.change",
                        "pool.effect",
                        "direct.change",
                        "half.change",
                        "late.change",
                    )
                ),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
    if tuple(seeds) == t.SEEDS:
        report = summarize(fits, design, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if report != load(path):
                raise ValueError("First departure estimates differ")
        else:
            save(path, report)
        return report
    return fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seeds", nargs="+", type=int, default=t.SEEDS)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--motors", type=Path, default=b.SOURCE)
    mode = p.add_mutually_exclusive_group()
    for name in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + name, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
