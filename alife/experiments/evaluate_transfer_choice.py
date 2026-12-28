"""Move a choice network between valve control and mobile steering."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from alife.analysis.estimates import paired_curves
from alife.experiments import evaluate_bouts as e
from alife.experiments import transfer_choice as t
from alife.experiments.archive import load, save
from alife.habitats.inlets import Inlets, rooted
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable
from alife.neural.choices import SampleValues
from alife.neural.repertoire import ReinforcedChoice

RULES = ("pool", "direct", "private", "values", "chance", "constant")
MOBILE = (*RULES, "half", "double", *e.TYPES)
FLOWS = {
    "original": t.FLOW,
    "two": replace(t.FLOW, bands=2),
    "five": replace(t.FLOW, bands=5),
    "stable": replace(t.FLOW, hazard=0.0),
    "rapid": replace(t.FLOW, hazard=0.18),
}
BOOT = 178401
OUT = Path("runs/transfer-choice/evaluation")
ROOT_KEYS = ("food", "match", "use", "ceiling")
MOBILE_KEYS = ("probability", "rough", "food")
SCALE = {"half": 0.5, "double": 2.0}


@dataclass(frozen=True)
class Design:
    flows: int = 1024
    steps: int = 80
    course: e.Course = e.Course()

    def __post_init__(self):
        if min(self.flows, self.steps) < 1:
            raise ValueError("Use positive stationary test dimensions")


DEFAULT = Design()


class UniformMeal(nn.Module):
    """Replace every completed body's reading while preserving its choices."""

    def __init__(self, rule):
        super().__init__()
        self.rule = rule
        self.gene_shapes = getattr(rule, "gene_shapes", {})

    def initial(self, layout, options):
        return self.rule.initial(layout, options)

    def forward(self, memory, payoff, draw, *genes):
        return self.rule(memory, torch.ones_like(payoff), draw, *genes)


def selector(rules, key, n, course):
    if key == "values":
        return SampleValues()
    if key in ("private", "chance", *e.TYPES):
        return ReinforcedChoice(n, course.settings.rates, key == "private")
    if key == "constant":
        return UniformMeal(rules["pool"])
    if key in SCALE:
        return rules["pool"]
    return rules[key]


def record(samples):
    x = samples.double()
    return {"trajectory": x.mean(1).tolist(), "lives": x.mean(0).tolist()}


def at_inlet(state, step):
    f = state.fields
    r = step.records[Inlets.name]
    good = f["usable"]
    upper = f["concentration"].amax(-2).gather(-1, good[..., None]).squeeze(-1)
    upper = f["base"] + f["coefficient"] * upper
    prob = r.signals["probability"].gather(-1, good[..., None]).squeeze(-1)
    return torch.stack(
        (
            r.events["received"],
            prob,
            (r.signals["index"] == good).float(),
            upper,
            r.signals["index"],
            r.actions["open"],
        ),
        -1,
    )[:, 0]


@torch.inference_mode()
def stationary(rules, seed, cfg=DEFAULT, device="cpu"):
    result = {}
    for name, flow in FLOWS.items():
        rows = {}
        for k in RULES:
            policy = selector(rules, k, flow.bands, cfg.course)
            sim = rooted(policy, flow).to(device)
            state = sim.start(cfg.flows, seed=seed)
            if k == "pool":
                draws = DrawTable(cfg.steps, state.device, seed, signature(sim, state))
            _, x = Segment(sim, at_inlet)(state, draws, cfg.steps)
            if k == "pool":
                start = x[0]
                upper = x[..., 3]
            if (
                not torch.equal(start[:, 2:], x[0, :, 2:])
                or not torch.equal(start[:, 0], x[0, :, 0])
                or (x[0, :, 1] - 1 / flow.bands).abs().max() > 1e-6
                or not torch.equal(x[..., 3], upper)
            ):
                raise ValueError("Initial choices or physical flows differ")
            if (x[..., 0] > upper + 1e-6).any():
                raise ValueError("Intake above best accessible inlet")
            rows[k] = record(x[..., :4])
        result[name] = rows
    return result


@torch.inference_mode()
def mobile(rules, weights, seed, cfg=DEFAULT, device="cpu", capture=0):
    result = {k: {} for k in e.TYPES}
    course = cfg.course
    w = weights.to(device)
    d = course.settings.duration
    count = course.pre + course.post
    first_rows = {}
    for k in MOBILE:
        policy = selector(rules, k, 2, course)
        local = replace(
            course,
            settings=replace(
                course.settings, unit=course.settings.unit / SCALE.get(k, 1.0)
            ),
        )
        bank = w
        if k in e.TYPES:
            j = e.TYPES.index(k)
            bank = w[j : j + 1].expand_as(w)
        engines = {
            name: e.b.build(bank[None], track, cfg=local.settings, selector=policy)
            for name, track in e.b.a.TRACKS.items()
        }
        ops = {
            name: Segment(engine, e.measure, capture=capture)
            for name, engine in engines.items()
        }
        state = engines["rough"].start(course.worlds, seed=seed)
        if k == "pool":
            draws = DrawTable(
                d * count, state.device, seed, signature(engines["rough"], state)
            )
        for first, second in (e.TYPES, e.TYPES[::-1]):
            middle, a = ops[first](state, draws, d * course.pre)
            _, b = ops[second](middle, draws, d * course.post)
            learned = k not in ("chance", *e.TYPES)
            raw = e.reduce_steps(
                torch.cat((a, b)),
                draws.series[e.DRAW],
                local,
                learn=learned,
                fixed=k if k in e.TYPES else None,
            )
            if k == "pool":
                first_rows[first] = raw[0]
            if k not in e.TYPES and (
                not torch.equal(first_rows[first][:, 1:4], raw[0, :, 1:4])
                or (raw[0, :, 0] - 0.5).abs().max() > 1e-6
            ):
                raise ValueError("Disagreement at the first decision")
            # Sum intake over a complete bout. All times in the archive are
            # decision indices, with food also reported in whole-life units.
            result[first][k] = record(
                torch.stack((raw[..., 0], raw[..., 1], raw[..., 2] * d), -1)
            )
    return result


def read_series(row, n, steps, bounds):
    if row.keys() != {"trajectory", "lives"}:
        raise ValueError("Missing time or life averages")
    upper = torch.tensor(bounds, dtype=torch.float64)
    x, y = (torch.tensor(row[k], dtype=torch.float64) for k in ("trajectory", "lives"))
    for val, size in ((x, steps), (y, n)):
        if (
            val.shape != (size, len(bounds))
            or not val.isfinite().all()
            or (val < 0).any()
            or (val > upper + 1e-6).any()
        ):
            raise ValueError("Invalid count, probability or intake")
    e.close(x.mean(0), y.mean(0))
    return x, y


def inspect(flow, moving, cfg=DEFAULT):
    if flow.keys() != FLOWS.keys() or set(moving) != set(e.TYPES):
        raise ValueError("Need every flow and both surface histories")
    metrics = {}
    curves = {}
    c = cfg.course
    count = c.pre + c.post
    for name, setting in FLOWS.items():
        if set(flow[name]) != set(RULES):
            raise ValueError("Incomplete stationary controls")
        for k in RULES:
            key = name + "." + k + "."
            x, y = read_series(flow[name][k], cfg.flows, cfg.steps, (4.45, 1, 1, 4.45))
            if k == "pool":
                upper = y[:, 3]
                start = x[0]
            e.close(y[:, 3], upper)
            e.close(x[0], start, atol=1e-6)
            if (
                (y[:, 0] > upper + 1e-6).any()
                or (x[:, 0] > x[:, 3] + 1e-6).any()
                or abs(float(x[0, 1]) - 1 / setting.bands) > 1e-6
            ):
                raise ValueError("Invalid intake ceiling or starting probability")
            if k == "chance":
                e.close(x[:, 1], torch.full_like(x[:, 1], 1.0 / setting.bands))
            for j, m in enumerate(ROOT_KEYS):
                metrics[key + m] = float(y[:, j].mean())
                curves[key + m] = x[:, j].tolist()
    for first in e.TYPES:
        if set(moving[first]) != set(MOBILE):
            raise ValueError("Incomplete mobile controls")
        for k in MOBILE:
            key = first + "." + k + "."
            x, y = read_series(
                moving[first][k],
                c.worlds,
                count,
                (1, 1, e.b.a.COVER.rate * c.settings.duration),
            )
            if k == "pool":
                start = x[0]
            if k not in e.TYPES:
                e.close(x[0], start, atol=1e-6)
                if abs(float(x[0, 0]) - 0.5) > 1e-6:
                    raise ValueError("Unexpected initial preference")
            if k in e.TYPES or k == "chance":
                p = 0.5 if k == "chance" else float(k == "rough")
                for series in (x, y):
                    e.close(series[:, 0], torch.full_like(series[:, 0], p))
                    if k != "chance":
                        e.close(series[:, 1], series[:, 0])
            metrics[key + "total"] = float(y[:, 2].mean() * count)
            for j, m in enumerate(MOBILE_KEYS):
                curves[key + m] = x[:, j].tolist()
                for part, indices in (
                    ("pre", slice(c.pre - c.window, c.pre)),
                    ("before", slice(c.pre)),
                    ("early", slice(c.pre, c.pre + c.window)),
                    ("late", slice(-c.window, None)),
                    ("after", slice(c.pre, None)),
                ):
                    metrics[key + part + "." + m] = float(x[indices, j].mean())
        metrics[first + ".best.total"] = max(
            metrics[f"{first}.{k}.total"] for k in e.TYPES
        )
    for k in (*MOBILE, "best"):
        metrics[k + ".total"] = (
            sum(metrics[f"{first}.{k}.total"] for first in e.TYPES) * 0.5
        )
    for name in ("", *(k + "." for k in e.TYPES)):
        for k in (*MOBILE[1:], "best"):
            metrics[name + "pool-" + k + ".total"] = (
                metrics[name + "pool.total"] - metrics[name + k + ".total"]
            )
    for name in FLOWS:
        for k in RULES[1:]:
            metrics[name + ".pool-" + k + ".food"] = (
                metrics[name + ".pool.food"] - metrics[name + "." + k + ".food"]
            )
    return {"metrics": metrics, "curves": curves}


def summarize(rows, *, repeats=32768):
    if set(rows) != set(t.SEEDS):
        raise ValueError("Keep all registered fits")
    fits = [rows[s] for s in t.SEEDS[1:]]
    metrics = {
        k: torch.tensor([[v["metrics"][k]] for v in fits], dtype=torch.float64)
        for k in fits[0]["metrics"]
    }
    curves = {
        k: torch.tensor([v["curves"][k] for v in fits], dtype=torch.float64)
        for k in fits[0]["curves"]
    }
    return {
        "seeds": list(t.SEEDS),
        "followup": list(t.SEEDS[1:]),
        "fits": {str(s): v for s, v in rows.items()},
        "means": {k: float(x.mean()) for k, x in metrics.items()},
        "curves": {k: x.mean(0).tolist() for k, x in curves.items()},
        "intervals": paired_curves(metrics, seed=BOOT, repeats=repeats),
    }


def study(
    out=OUT,
    root=t.ROOT,
    *,
    motors=e.b.SOURCE,
    seeds=t.SEEDS,
    device="cpu",
    capture=0,
    cfg=DEFAULT,
    fit=t.DEFAULT,
    resume=False,
    audit=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or set(seeds) - set(t.SEEDS)
        or len(set(seeds)) != len(seeds)
        or sum((resume, audit, reproduce)) > 1
    ):
        raise ValueError("Select distinct registered runs and one mode")
    rows = {}
    for seed in seeds:
        start = monotonic()
        pair = e.b.a.SEEDS[t.SEEDS.index(seed)]
        rules = {k: t.read(root, seed, k, fit=fit) for k in t.MODES}
        bank = e.b.bank(pair, motors)
        protocol = {
            "fit": seed,
            "pair": pair,
            "stationary": seed + 100,
            "mobile": seed + 200,
            "design": asdict(cfg),
            "tuning": asdict(fit),
            "networks": {
                k: {name: v.tolist() for name, v in r.state_dict().items()}
                for k, r in rules.items()
            },
            "motors": bank.tolist(),
            "scales": SCALE,
            "value_rule": {
                k: getattr(SampleValues(), k) for k in ("rate", "scale", "prior")
            },
            "flows": {k: asdict(v) for k, v in FLOWS.items()},
            "tracks": {k: asdict(v) for k, v in e.b.a.TRACKS.items()},
            "cover": asdict(e.b.a.COVER),
            "ground": asdict(e.b.a.GROUND),
            "inlet_columns": list(ROOT_KEYS),
            "mobile_columns": list(MOBILE_KEYS),
        }
        path = out / f"choice-{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            saved = load(path)
            if saved["settings"] != protocol:
                raise ValueError("Changing trained rules, motors or protocol")
            flow, run = saved["inlets"], saved["movement"]
        if not reuse or reproduce:
            flow = stationary(rules, seed + 100, cfg, device)
            run = mobile(rules, bank, seed + 200, cfg, device, capture)
            if reproduce and (saved["inlets"] != flow or saved["movement"] != run):
                raise ValueError("Changed measurements")
        rows[seed] = inspect(flow, run, cfg)
        if not reuse:
            save(
                path,
                {
                    "settings": protocol,
                    "torch": str(torch.__version__),
                    "device": str(device),
                    "capture": capture,
                    "inlets": flow,
                    "movement": run,
                },
            )
        m = rows[seed]["metrics"]
        print(
            seed,
            "flow",
            round(m["original.pool.food"], 4),
            "mobile",
            *(f"{k}={m[k + '.total']:.3f}" for k in (*MOBILE, "best")),
            "seconds",
            round(monotonic() - start, 1),
            flush=True,
        )
    if set(rows) == set(t.SEEDS):
        final = summarize(rows, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != final:
                raise ValueError("Inconsistent paired estimates")
        else:
            save(path, final)
        return final
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--root", type=Path, default=t.ROOT)
    p.add_argument("--motors", type=Path, default=e.b.SOURCE)
    p.add_argument("--device", default="cpu")
    p.add_argument("--capture", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=t.SEEDS)
    mode = p.add_mutually_exclusive_group()
    for flag in ("audit", "resume", "reproduce"):
        mode.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
