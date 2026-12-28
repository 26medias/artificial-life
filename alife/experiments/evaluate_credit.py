"""Measure the value of timing and sensory access during private reinforcement."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_estimate
from alife.experiments import train_credit as training
from alife.experiments.archive import load, save
from alife.experiments.credit import BLOCKS, DEFAULT_FIELD, GROUP
from alife.experiments.credit_course import Course

BOOT = 131291
TRAINING = training.Fit()
FRACTIONS = tuple(i / 10 for i in range(11))
LOTTERY = {f"lottery_{i}": x for i, x in enumerate(FRACTIONS)}
SPLIT = {f"split_{i}": x for i, x in enumerate(FRACTIONS)}
FIXED = {
    "original": (1.0, 1.0),
    "high_pump": (1.0, 3.0),
    "both": (3.0, 3.0),
    "off": (0.0, 0.0),
}
SCENES = ("home", "inertia", "focal")
MEASURES = (
    "net",
    "food",
    "earned",
    "paid",
    "spent",
    "contact",
    "moving",
    "extract",
    "offer",
    "motor_gain",
    "pump_gain",
)
CONTEXTS = (
    "away_idle",
    "away_used",
    "contact_idle",
    "contact_used",
    "extracted",
    "offered",
    "injured",
)
WINDOWS = ("early", "late", "all")


@dataclass(frozen=True)
class Trial:
    worlds: int = 512
    window: int = 128
    delay: int = 32
    seed: int = 131251
    inertia: float = 0.55

    @property
    def steps(self):
        return 4 * self.window

    def __post_init__(self):
        if (
            self.worlds < 1
            or not 0 < self.delay < self.window - 1
            or not 0 < self.inertia < 1
        ):
            raise ValueError(
                "Choose positive worlds, a valid delay and nonzero inertia"
            )


def delay_gain(gains, cfg):
    """Hold tick zero fixed. Only effective choices are eligible for delay."""
    if len(gains) != cfg.steps:
        raise ValueError("Use four complete windows")
    a, b = gains.split((cfg.window, 3 * cfg.window))
    return torch.cat(
        (
            a[:1],
            a[1:].roll(cfg.delay, 0),
            b.unflatten(0, (3, cfg.window)).roll(cfg.delay, 1).flatten(0, 1),
        )
    )


def controls(rule, draws):
    """Fixed probabilities share the learned policy's lottery quantiles."""
    if rule in LOTTERY:
        motor = draws[:, 2] < LOTTERY[rule]
        return torch.stack((motor, ~motor), -1).to(draws.dtype) * 3
    if rule in SPLIT:
        p = SPLIT[rule]
        pair = (3 * p, 3 * (1 - p))
    else:
        pair = FIXED[rule]
    return draws.new_tensor(pair).expand(len(draws), *draws.shape[2:], 2)


def setting(scene, rule, draws):
    if scene == "focal":
        mask = torch.ones_like(draws[0, 0], dtype=torch.bool)
        mask[:, 0] = False
        other = controls("lottery_5", draws)
        if rule == "leaky":
            return {"override": other, "override_mask": mask}
        return {
            "override": torch.where(mask[None, ..., None], other, controls(rule, draws))
        }
    if rule in LOTTERY or rule in SPLIT or rule in FIXED:
        return {"override": controls(rule, draws)}
    return {}


def contexts(h):
    e = h.events
    contact = e["contacts"] > 0
    using = h.actions["pump"].ne(0)
    # Classify completed actions externally. The next proposal was formed
    # from the consequences locally available to that same body.
    groups = (
        ~contact & ~using,
        ~contact & using,
        contact & ~using,
        contact & using,
        e["extracted"] > 0,
        e["offered"] > 0,
        e["injury"] > 0,
    )
    proposals = h.signals["proposed"][1:, ..., 1] / 3
    mask = torch.stack(groups, -1)[:-1]
    count = mask.sum((0, 1, 2))
    rate = (proposals[..., None] * mask).double().sum((0, 1, 2)) / count.clamp_min(1)
    return {
        name: {"count": n, "probability": p if n else None}
        for name, n, p in zip(CONTEXTS, count.tolist(), rate.tolist(), strict=True)
    }


def describe(h, life, scene, cfg, *, analyze=False):
    original = life.state.groups[GROUP]
    pop = h.state.groups[GROUP]
    e = h.events
    if not pop.alive.all() or e["overflow"].abs().max() > 0:
        raise ValueError("An evaluation must have fully funded lives")
    torch.testing.assert_close(
        e["paid"].sum(-1), e["received"].sum(-1), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        e["earned"], e["received"] * DEFAULT_FIELD.efficiency, atol=0, rtol=0
    )
    # Reproduce the float32 settlement in its actual order. A long sum of
    # small transactions has different rounding from a funded reserve.
    opening = h.signals["opening"]
    closing = torch.cat((opening[1:], pop.body["energy"][None]))
    torch.testing.assert_close(opening[0], original.body["energy"], atol=0, rtol=0)
    settled = opening - e["spent"] - e["paid"] + e["food"] + e["earned"]
    torch.testing.assert_close(closing, settled, atol=0, rtol=0)
    torch.testing.assert_close(
        h.net, e["food"] + e["earned"] - e["spent"] - e["paid"], rtol=0, atol=0
    )
    drift = (closing - opening).double() - h.net.double()
    commands = h.actions["pump"] * original.body["polarity"]
    slots = slice(0, 1) if scene == "focal" else slice(None)

    def quarters(x):
        return (
            x[..., slots]
            .unflatten(0, (4, cfg.window))
            .mean((1, 3), dtype=torch.float64)
            .T
        )

    gains = h.signals["gain"]
    data = (
        h.net,
        e["food"],
        e["earned"],
        e["paid"],
        e["spent"],
        e["contacts"] > 0,
        h.actions["motor"] != 0,
        commands > 0,
        commands < 0,
        gains[..., 0],
        gains[..., 1],
    )
    result = {
        "rounding": {
            "max_tick": float(drift.abs().max()),
            "max_life": float(drift.sum(0).abs().max()),
            "per_tick": float(drift.mean()),
        },
        "net": quarters(h.net).tolist(),
        "population": h.net.unflatten(0, (4, cfg.window))
        .mean((1, 2, 3), dtype=torch.float64)
        .tolist(),
        "means": {
            name: quarters(x).mean(0).tolist()
            for name, x in zip(MEASURES, data, strict=True)
        },
    }
    if analyze:
        result["contexts"] = contexts(h)
    return result


@torch.inference_mode()
def measured(cfg, scene, brain, device, rules):
    course = Course(brain, device, inertia=cfg.inertia if scene == "inertia" else 0.0)
    life, d = course.batch(cfg.worlds, cfg.steps, cfg.seed)
    data = {}
    for rule in rules:
        fixed = setting(scene, rule, d)
        natural = course.run(brain, life, d, details=True, **fixed)
        if "override" in fixed:
            used = natural.signals["gain"]
            target = fixed["override"]
            torch.testing.assert_close(used[:, :, 1:], target[:, :, 1:], rtol=0, atol=0)
            if "override_mask" not in fixed:
                torch.testing.assert_close(
                    used[:, :, 0], target[:, :, 0], rtol=0, atol=0
                )
        analyze = scene == "home" and rule in ("leaky", "direct", "independent")
        data[rule] = describe(natural, life, scene, cfg, analyze=analyze)
        if scene == "home" and rule == "leaky":
            gains = natural.signals["gain"]
            delayed = delay_gain(gains, cfg)
            replay = course.run(brain, life, d, override=gains, details=True)
            torch.testing.assert_close(natural.actions, replay.actions, rtol=0, atol=0)
            torch.testing.assert_close(
                natural.state.tensors(), replay.state.tensors(), rtol=0, atol=0
            )
            del replay
            result = course.run(brain, life, d, override=delayed, details=True)
            data["delay"] = describe(result, life, scene, cfg)
            del result
            for block in BLOCKS:
                result = course.run(brain, life, d, block=block, details=True)
                data["block_" + block] = describe(result, life, scene, cfg)
                del result
        del natural
    return data


def finite(x, shape):
    y = torch.tensor(x, dtype=torch.float64)
    if y.shape != shape or not y.isfinite().all():
        raise ValueError("Invalid outcome dimensions or nonfinite measurement")
    return y


def verify(cfg, scene, rule, result):
    err = result["rounding"]
    peak = err["max_tick"]
    if not (
        0 <= peak <= 0.00013
        and abs(err["per_tick"]) <= peak
        and 0 <= err["max_life"] <= cfg.steps * peak
    ):
        raise ValueError(
            "Reserve rounding exceeds the bound for four float32 transactions"
        )
    net = finite(result["net"], (cfg.worlds, 4))
    population = finite(result["population"], (4,))
    m = {k: finite(result["means"][k], (4,)) for k in MEASURES}

    def close(x, y):
        return torch.testing.assert_close(x, y, rtol=0, atol=1e-7)

    close(net.mean(0), m["net"])
    close(m["net"], m["food"] + m["earned"] - m["paid"] - m["spent"])
    close(
        m["spent"],
        DEFAULT_FIELD.basal
        + DEFAULT_FIELD.work * m["moving"]
        + DEFAULT_FIELD.cost * (m["extract"] + m["offer"]),
    )
    if scene != "focal":
        close(m["net"], population)
        close(m["paid"] * DEFAULT_FIELD.efficiency, m["earned"])
    for k in ("contact", "moving", "extract", "offer"):
        if m[k].min() < 0 or m[k].max() > 1:
            raise ValueError("Invalid action rate")
    if (m["extract"] + m["offer"] > 1.0000001).any():
        raise ValueError("Mutually exclusive pump commands")
    if any(m[k].min() < 0 or m[k].max() > 3 for k in ("motor_gain", "pump_gain")):
        raise ValueError("Invalid gain")
    if rule not in FIXED and rule != "independent":
        torch.testing.assert_close(
            m["motor_gain"] + m["pump_gain"],
            torch.full_like(population, 3.0),
            atol=2e-7,
            rtol=0,
        )
    if rule in FIXED or rule in SPLIT:
        a, b = (
            FIXED[rule] if rule in FIXED else (3 * SPLIT[rule], 3 * (1 - SPLIT[rule]))
        )
        for k, v in (("motor_gain", a), ("pump_gain", b)):
            torch.testing.assert_close(
                m[k], torch.full_like(population, v), atol=2e-7, rtol=0
            )
    if scene == "home" and rule in ("leaky", "direct", "independent"):
        rows = result["contexts"]
        total = (cfg.steps - 1) * cfg.worlds * 6
        if sum(rows[k]["count"] for k in CONTEXTS[:4]) != total:
            raise ValueError("Every update needs one previous context")
        for k in CONTEXTS:
            count = rows[k]["count"]
            p = rows[k]["probability"]
            if type(count) is not int or not 0 <= count <= total:
                raise ValueError("Invalid context count")
            if (count == 0 and p is not None) or (
                count > 0 and (p is None or not 0 <= p <= 1)
            ):
                raise ValueError("Invalid conditional update summary")
        if any(
            rows[k]["count"] > rows["contact_used"]["count"]
            for k in ("extracted", "offered")
        ):
            raise ValueError("Every outgoing request requires contact and pump use")
    return {"population": population, **m}


def specifications(model, scene):
    if model == "fixed":
        if scene == "focal":
            return tuple(LOTTERY)
        if scene == "home":
            return (*LOTTERY, *SPLIT, *FIXED)
        return (*LOTTERY, *SPLIT)
    if (
        model == "independent"
        and scene != "home"
        or model == "direct"
        and scene == "focal"
    ):
        return ()
    return (model,)


def audit_packet(packet, cfg, model):
    rows = {}
    for scene in SCENES:
        required = set(specifications(model, scene))
        if model == "leaky" and scene == "home":
            required.update(["delay", *["block_" + k for k in BLOCKS]])
        d = packet["data"][scene]
        if set(d) != required:
            raise ValueError("Missing or additional conditions")
        rows[scene] = {k: verify(cfg, scene, k, v) for k, v in d.items()}
        if model == "fixed" and scene != "focal":
            for i in (0, 10):
                if d[f"lottery_{i}"] != d[f"split_{i}"]:
                    raise ValueError(
                        "Deterministic endpoints of both controls must match"
                    )
    if model == "leaky":
        for k in ("motor_gain", "pump_gain"):
            torch.testing.assert_close(
                rows["home"]["leaky"][k], rows["home"]["delay"][k], atol=0, rtol=0
            )
    return rows


MODELS = ("leaky", "direct", "independent")


def evaluate(
    root,
    out,
    model,
    seed,
    device,
    *,
    cfg=Trial(),
    fit=TRAINING,
    resume=False,
    audit=False,
):
    t = monotonic()
    if model == "fixed":
        brain = training.initialize("leaky", 0)
        digest = None
    else:
        folder = "independent" if model == "independent" else "policies"
        kind = "leaky" if model == "independent" else model
        path = root / folder / f"{kind}-{seed}.json.gz"
        expected = replace(fit, budgeted=model != "independent")
        brain, _ = training.read(path, expected=(kind, seed, expected))
        digest = sha256(path.read_bytes()).hexdigest()
    meta = {
        "model": model,
        "seed": seed,
        "trial": asdict(cfg),
        "body": asdict(DEFAULT_FIELD),
        "settings": asdict(brain.policy.rates),
        "source_sha256": digest,
    }
    dest = out / ("fixed.json.gz" if model == "fixed" else f"{model}-{seed}.json.gz")
    cached = audit or (resume and dest.exists())
    if cached:
        packet = load(dest)
        if packet["meta"] != meta:
            raise ValueError("Training source or test settings do not match")
    else:
        packet = {
            "meta": meta,
            "device": str(device),
            "torch": str(torch.__version__),
            "data": {},
        }
        for scene in SCENES:
            rules = specifications(model, scene)
            packet["data"][scene] = (
                measured(cfg, scene, brain, device, rules) if rules else {}
            )
            if rules:
                print(
                    model, seed, scene, "seconds", round(monotonic() - t, 1), flush=True
                )
    audit_packet(packet, cfg, model)
    if not cached:
        save(dest, packet)
    return packet


def scores(data, key):
    a = data[key]
    return (a[0], a[-1], sum(a) / len(a))


def summarize(fixed, learned, seeds):
    result = {"seeds": list(seeds), "scenes": {}, "contexts": {}}
    for model in MODELS:
        rows = [
            learned[seed, model]["data"]["home"][model]["contexts"] for seed in seeds
        ]
        result["contexts"][model] = {k: [r[k] for r in rows] for k in CONTEXTS}
    for scene in SCENES:
        base = fixed["data"][scene]
        suite = {}
        for seed in seeds:
            for model in MODELS:
                for key, entry in learned[seed, model]["data"][scene].items():
                    suite.setdefault(key, []).append(entry)
        trials = {**{k: [v] for k, v in base.items()}, **suite}
        stats = {}
        for rule, entries in trials.items():
            matrix = {
                k: torch.tensor(
                    [row["means"][k] for row in entries], dtype=torch.float64
                )
                for k in MEASURES
            }
            matrix["population"] = torch.tensor(
                [row["population"] for row in entries], dtype=torch.float64
            )
            stats[rule] = {
                "curves": {k: v.mean(0).tolist() for k, v in matrix.items()},
                "net": {
                    window: [scores(row["means"], "net")[i] for row in entries]
                    for i, window in enumerate(WINDOWS)
                },
            }
        best = {}
        comparisons = {}
        for window in WINDOWS:
            best[window] = {
                "lottery": max(LOTTERY, key=lambda k: stats[k]["net"][window][0])
            }
            if scene != "focal":
                best[window]["split"] = max(
                    SPLIT, key=lambda k: stats[k]["net"][window][0]
                )

            def metric(key, window=window, stats=stats):
                return torch.tensor(stats[key]["net"][window], dtype=torch.float64)

            comparisons[window] = {}
            for comparator in (
                *best[window].values(),
                *suite,
                *[k for k in FIXED if k in stats],
            ):
                if comparator == "leaky":
                    continue
                d = metric("leaky") - metric(comparator)
                comparisons[window][comparator] = paired_estimate(d, seed=BOOT)
        result["scenes"][scene] = {"stats": stats, "best": best, "effects": comparisons}
    return result


def study(
    root,
    out,
    device,
    *,
    cfg=Trial(),
    fit=TRAINING,
    seeds=training.SEEDS,
    models=MODELS,
    resume=False,
    audit=False,
    only_fixed=False,
):
    def run(model, seed):
        return evaluate(
            root, out, model, seed, device, cfg=cfg, fit=fit, resume=resume, audit=audit
        )

    fixed = run("fixed", None)
    if only_fixed:
        return
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Provide distinct fit seeds")
    learned = {(seed, m): run(m, seed) for seed in seeds for m in models}
    if set(models) != set(MODELS):
        return
    summary = summarize(fixed, learned, seeds)
    path = out / "summary.json"
    if audit:
        if summary != load(path):
            raise ValueError("Paired estimates differ from the archived outcomes")
    else:
        save(path, summary)
    for scene, values in summary["scenes"].items():
        for window, target in values["best"].items():
            k = target["lottery"]
            print(scene, window, k, round(values["effects"][window][k]["mean"], 7))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/credit"))
    p.add_argument("--out", type=Path, default=Path("runs/credit/evaluation"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--seeds", type=int, nargs="+", default=training.SEEDS)
    p.add_argument("--only-fixed", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.device,
        seeds=args.seeds,
        models=args.models,
        resume=args.resume,
        audit=args.audit,
        only_fixed=args.only_fixed,
    )
