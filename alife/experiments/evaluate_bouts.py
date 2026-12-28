"""Test a within-life switch of the payoff from moving a passive object."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import bouts as b
from alife.experiments.archive import load, save
from alife.learning.segments import Segment, signature
from alife.learning.windows import DrawTable

SEEDS = tuple(range(177101, 177109))
BOOT = 177301
TYPES = ("rough", "smooth")
BRANCHES = ("stay", "switch", "erase", "freeze")
CONTROLS = ("chance", "rough", "smooth")
OUT = Path("runs/bouts")
DRAW = (("populations", b.GROUP, "controller", "selection"), 0)
NAMES = ("probability", "choice", "intake", "distance", "majority")


@dataclass(frozen=True)
class Course:
    worlds: int = 256
    pre: int = 20
    post: int = 60
    window: int = 10
    probe: int = 5
    settings: b.Settings = b.Settings()

    def __post_init__(self):
        if min(
            self.worlds, self.pre, self.post, self.probe, self.window
        ) < 1 or self.window > min(self.pre, self.post):
            raise ValueError(
                "Use positive dimensions and complete early and late windows"
            )


def measure(before, step):
    r = step.records[b.GROUP]
    return torch.stack(
        [
            r.signals["probability"][:, 0, 0],
            (r.signals["index"][:, 0] == 0).float(),
            r.events["received"][:, 0],
            r.events["displaced"][:, 0],
            r.signals["payoff"][:, 0],
            r.signals["boundary"][:, 0].float(),
        ],
        -1,
    )


def with_parameters(state, weights):
    pop = state.groups[b.GROUP]
    params = weights.expand_as(pop.genes["steering"])
    return replace(state, groups={b.GROUP: replace(pop, genes={"steering": params})})


def reset(state, initial, actor=None):
    """Retain everything physical. Transfer only actor coefficients if specified."""
    memory = initial.groups[b.GROUP].memory
    if actor is not None:
        memory = {**memory, "actor": actor}
    return replace(
        state, groups={b.GROUP: replace(state.groups[b.GROUP], memory=memory)}
    )


def reduce_steps(raw, draws, cfg, *, learn=True, fixed=None, force_first=False):
    """Check every sampled option and completed bout before reducing time."""
    d = cfg.settings.duration
    x = raw.view(-1, d, cfg.worlds, 6)
    p, chosen, eaten, moved, credited, boundary = x.unbind(-1)
    expected = draws[::d, :, 0] < p[:, 0]
    if force_first:
        expected[0] = True
    if (
        not x.isfinite().all()
        or (boundary[:, 0] != 1).any()
        or boundary[:, 1:].any()
        or not torch.equal(p, p[:, :1].expand_as(p))
        or not torch.equal(chosen, chosen[:, :1].expand_as(chosen))
        or not torch.equal(chosen[:, 0].bool(), expected)
        or credited[:, 1:].any()
    ):
        raise ValueError("Inconsistent sampling, preference, or bout timing")
    average = eaten.double().mean(1)
    if learn and not torch.allclose(
        credited[1:, 0].double(), average[:-1] / cfg.settings.unit, rtol=2e-6, atol=1e-6
    ):
        raise ValueError("A reward was credited to the wrong bout")
    prob = p[:, 0]
    take = chosen[:, 0]
    if fixed is not None:
        # Both indices mapped to the same network. Record the motor executed.
        prob = take = torch.full_like(prob, float(fixed == "rough"))
    return torch.stack(
        (prob, take, average, moved.double().sum(1), (prob > 0.5).double()), -1
    )


def record(values, cfg, *, private=False):
    """One curve over bouts, plus per-world estimates for the paired endpoints."""
    w = min(cfg.window, len(values))
    data = {
        "trajectory": values.mean(1).tolist(),
        "mean": values.mean(0).tolist(),
        "early": values[:w].mean(0).tolist(),
        "late": values[-w:].mean(0).tolist(),
        "last": values[-1].tolist(),
    }
    if private:
        data["history"] = values[:, :, :3].float().tolist()
    return data


class Assay:
    def __init__(self, cfg, device="cpu", capture=0):
        self.cfg = cfg
        self.d = cfg.settings.duration
        blank = torch.zeros(1, 2, b.a.policy().dimensions, device=device)
        self.engines = {
            (k, learn): b.build(blank, track, cfg=cfg.settings, learn=learn)
            for k, track in b.a.TRACKS.items()
            for learn in (True, False)
        }
        self.operations = {
            k: Segment(v, measure, capture=capture) for k, v in self.engines.items()
        }
        self.start = self.engines["rough", True]
        dry = self.start.start(cfg.worlds, seed=0)
        self.requests = signature(self.start, dry)
        self.device = dry.device

    def initial(self, seed, weights, count):
        state = with_parameters(self.start.start(self.cfg.worlds, seed=seed), weights)
        draws = DrawTable(count * self.d, state.device, seed, self.requests)
        return state, draws

    def run(self, state, draws, length, disk, *, learn=True, fixed=None):
        after, raw = self.operations[disk, learn](state, draws, length * self.d)
        uniforms = draws.series[DRAW][state.tick : after.tick]
        rows = reduce_steps(raw, uniforms, self.cfg, learn=learn, fixed=fixed)
        return after, rows

    def preference(self, state, draws):
        # Settle the last bout's feedback with a dry decision. The result's
        # body, new motor action and clock are discarded.
        step = self.start(state, stream=draws.at(state.tick))
        return step.state.groups[b.GROUP].memory["actor"]

    @torch.inference_mode()
    def evaluate(self, weights, seed):
        cfg = self.cfg
        weights = weights.to(self.device)
        start, draws = self.initial(seed, weights, cfg.pre + cfg.post)
        probe, test = self.initial(seed + 100, weights, cfg.probe)
        records = {}
        actors = {}
        for first, second in (TYPES, TYPES[::-1]):
            checkpoint, prefix = self.run(start, draws, cfg.pre, first)
            actor = self.preference(checkpoint, draws)
            actors[first] = actor[:, 0].tolist()
            parts = {"pre": record(prefix, cfg, private=True)}
            for key in BRANCHES:
                origin = checkpoint
                disk = first if key == "stay" else second
                if key in ("erase", "freeze"):
                    origin = reset(
                        checkpoint, start, actor if key == "freeze" else None
                    )
                _, rows = self.run(origin, draws, cfg.post, disk, learn=key != "freeze")
                if key == "stay":
                    initial_probability = rows[0, :, :2]
                elif key != "erase" and not torch.equal(
                    initial_probability, rows[0, :, :2]
                ):
                    raise ValueError("A future change reached the previous decision")
                parts[key] = record(rows, cfg, private=key != "freeze")
            for key in CONTROLS:
                fixed = key if key in TYPES else None
                origin = start
                if fixed:
                    i = TYPES.index(key)
                    origin = with_parameters(
                        start, weights[i : i + 1].expand_as(weights)
                    )
                checkpoint, early = self.run(
                    origin, draws, cfg.pre, first, learn=False, fixed=fixed
                )
                _, late = self.run(
                    checkpoint, draws, cfg.post, second, learn=False, fixed=fixed
                )
                parts[key + "_pre"] = record(early, cfg)
                parts[key] = record(late, cfg)
            transfer = reset(probe, probe, actor)
            for k in TYPES:
                _, rows = self.run(transfer, test, cfg.probe, k, learn=False)
                parts["probe_" + k] = record(rows, cfg)
            records[first] = parts
        return {"actors": actors, "paths": records}


def reconstruct(history, settings):
    """Rebuild a two-choice actor in float64 using only observed intake and choices.

    With a constant critic, no discount and no trace, the two preference
    updates are opposite. Track one logit analytically and audit each reading.
    """
    r = settings.rates
    if r.discount or r.trace:
        raise ValueError("This comparison needs immediate bout credit")
    logit = torch.zeros(history.shape[1], dtype=torch.float64)
    value = torch.zeros_like(logit)
    limit = r.max_norm / 2**0.5
    error = torch.zeros(())
    for frame in history:
        observed, used, food = frame.unbind(1)
        expected = (2 * logit).sigmoid()
        error = torch.maximum(error, (observed - expected).abs().max())
        delta = food / settings.unit - value
        logit = (r.retention * logit + r.actor * delta * (used - expected)).clamp(
            -limit, limit
        )
        value = (r.retention * value + r.critic * delta).clamp(-r.max_norm, r.max_norm)
    return torch.stack([logit, -logit], -1), float(error)


def close(x, y, atol=3e-7):
    if not torch.allclose(x, y, rtol=0, atol=atol):
        raise ValueError("Measurements disagree")


def validate_path(raw, cfg, n, *, private):
    series = {
        k: torch.tensor(raw[k], dtype=torch.float64)
        for k in ("trajectory", "mean", "early", "late", "last")
    }
    for k, row in series.items():
        if (
            row.shape != (n if k == "trajectory" else cfg.worlds, len(NAMES))
            or not row.isfinite().all()
        ):
            raise ValueError("Invalid trajectory shape or values")
        maxes = row.new_tensor(
            [
                1.0,
                1.0,
                b.a.COVER.rate,
                b.a.TRACK.speed * cfg.settings.duration / (1 - b.a.TRACK.retention),
                1.0,
            ]
        )
        if (row < 0).any() or (row > maxes + 1e-6).any():
            raise ValueError("Invalid probabilities, stock or travel")
    if any(
        (series["last"][:, i] != series["last"][:, i].round()).any() for i in (1, 4)
    ):
        raise ValueError("One final choice and preference per life required")
    if not torch.equal(series["last"][:, 4].bool(), series["last"][:, 0] > 0.5):
        raise ValueError("Incorrect final preference fraction")
    traj = series["trajectory"]
    w = min(cfg.window, n)
    for k, r in (
        ("mean", traj),
        ("early", traj[:w]),
        ("late", traj[-w:]),
        ("last", traj[-1:]),
    ):
        close(series[k].mean(0), r.mean(0))
    if private != ("history" in raw):
        raise ValueError("Missing learning records or unexpected learning")
    if private:
        h = torch.tensor(raw["history"], dtype=torch.float64)
        if (
            h.shape != (n, cfg.worlds, 3)
            or not h.isfinite().all()
            or h.min() < 0
            or h.max() > 1
            or h[:, :, 2].max() > b.a.COVER.rate + 1e-6
            or (h[:, :, 1] != h[:, :, 1].round()).any()
        ):
            raise ValueError("Invalid individual learning data")
        close(h.mean(1), traj[:, :3])
        close((h[..., 0] > 0.5).double().mean(1), traj[:, 4])
        for k, r in (("mean", h), ("early", h[:w]), ("late", h[-w:]), ("last", h[-1:])):
            close(series[k][:, :3], r.mean(0))
            close(series[k][:, 4], (r[..., 0] > 0.5).double().mean(0))
        series["history"] = h
    return series


def inspect(data, cfg):
    values = {}
    curves = {}
    errors = []
    for first in TYPES:
        actor = torch.tensor(data["actors"][first], dtype=torch.float64)
        if (
            actor.shape != (cfg.worlds, 2)
            or not actor.isfinite().all()
            or actor.norm(dim=-1).max() > cfg.settings.rates.max_norm + 1e-5
        ):
            raise ValueError("Invalid acquired preference")
        p = actor.softmax(-1)[:, 0]
        values[first + ".actor"] = float(p.mean())
        rows = {}
        expected = {
            "pre",
            *BRANCHES,
            *CONTROLS,
            *(k + "_pre" for k in CONTROLS),
            *("probe_" + k for k in TYPES),
        }
        if expected != set(data["paths"][first]):
            raise ValueError("Incomplete comparison")
        for k, raw in data["paths"][first].items():
            n = (
                cfg.probe
                if k.startswith("probe_")
                else cfg.pre
                if k.endswith("pre")
                else cfg.post
            )
            series = validate_path(
                raw, cfg, n, private=k in ("pre", "switch", "stay", "erase")
            )
            rows[k] = series
            name = first + "." + k
            for j, metric in enumerate(NAMES):
                curves[name + "." + metric] = series["trajectory"][:, j].tolist()
                for part in ("mean", "early", "late", "last"):
                    values[name + "." + part + "." + metric] = float(
                        series[part][:, j].mean()
                    )
            if k in ("freeze", "probe_rough", "probe_smooth"):
                close(series["mean"][:, 0], p)
                close(series["trajectory"][:, 0], p.mean().expand(n))
            for arm, q in (("chance", 0.5), ("rough", 1.0), ("smooth", 0.0)):
                if k in (arm, arm + "_pre"):
                    close(series["mean"][:, 0], torch.full_like(p, q))
                    if arm != "chance":
                        close(series["mean"][:, 1], torch.full_like(p, q))
        pre = rows["pre"]["history"]
        learned, error = reconstruct(pre, cfg.settings)
        errors.extend([error, float((learned - actor).abs().max())])
        for branch in ("switch", "stay", "erase"):
            h = rows[branch]["history"]
            test = h if branch == "erase" else torch.cat([pre, h])
            _, error = reconstruct(test, cfg.settings)
            errors.append(error)
            close(h[0, :, 0], p if branch != "erase" else torch.full_like(p, 0.5))
        close(rows["stay"]["history"][0, :, :2], rows["switch"]["history"][0, :, :2])
        close(
            rows["freeze"]["trajectory"][:1, :3], rows["switch"]["trajectory"][:1, :3]
        )
        for key in ("mean", "early", "late", "last", "trajectory"):
            close(rows["probe_rough"][key][:, :2], rows["probe_smooth"][key][:, :2])
        for k in ("switch", *CONTROLS):
            initial = "pre" if k == "switch" else k + "_pre"
            intake = (
                cfg.pre * rows[initial]["mean"][:, 2] + cfg.post * rows[k]["mean"][:, 2]
            )
            values[first + "." + k + ".total"] = float(
                intake.mean() * cfg.settings.duration
            )
    if max(errors) > 2e-4:
        raise ValueError(f"Preference audit error {max(errors)}")
    return {"metrics": values, "curves": curves, "error": max(errors)}


def estimates(records, *, repeats=32768):
    if set(records) != set(SEEDS):
        raise ValueError("Use all registered pairs")
    fits = [records[s] for s in SEEDS[1:]]
    values = {
        k: torch.tensor([[r["metrics"][k]] for r in fits], dtype=torch.float64)
        for k in fits[0]["metrics"]
    }
    curves = {
        k: torch.tensor([r["curves"][k] for r in fits], dtype=torch.float64)
        for k in fits[0]["curves"]
    }
    contrasts = {}
    for first in TYPES:
        other = first + "."
        full = values[other + "switch.total"]
        contrasts[other + "switch.total"] = full
        for arm in CONTROLS:
            contrasts[f"{first}.switch-{arm}.total"] = (
                full - values[f"{first}.{arm}.total"]
            )
        contrasts[other + "switch-best.total"] = full - torch.maximum(
            values[other + "rough.total"], values[other + "smooth.total"]
        )
        for arm in BRANCHES:
            for part in ("early", "late", "mean", "last"):
                for name in ("probability", "intake", "majority"):
                    k = f"{first}.{arm}.{part}.{name}"
                    contrasts[k] = values[k]
                    if arm in ("freeze", "erase"):
                        contrasts[f"{first}.switch-{arm}.{part}.{name}"] = (
                            values[f"{first}.switch.{part}.{name}"] - values[k]
                        )
        for m in ("intake", "probability", "choice"):
            k = f"probe_{first}.mean.{m}"
            contrasts[k] = values["rough." + k] - values["smooth." + k]
    for part in ("mean", "early", "late", "last"):
        for name in ("probability", "choice", "intake", "majority"):
            k = part + "." + name
            contrasts["effect." + k] = (
                values["rough.stay." + k]
                - values["rough.switch." + k]
                + values["smooth.switch." + k]
                - values["smooth.stay." + k]
            ) * 0.5
    contrasts["actor"] = values["rough.actor"] - values["smooth.actor"]
    for k in ("switch-best", "switch-chance", "switch-rough", "switch-smooth"):
        contrasts[k + ".total"] = 0.5 * (
            contrasts["rough." + k + ".total"] + contrasts["smooth." + k + ".total"]
        )
    for k in ("erase", "freeze"):
        for part in ("early", "late", "mean"):
            tag = f"switch-{k}.{part}.intake"
            contrasts[tag] = 0.5 * (
                contrasts["rough." + tag] + contrasts["smooth." + tag]
            )
    for first in TYPES:
        for arm in ("stay", "switch", "erase", "freeze"):
            k = f"{first}.{arm}.probability"
            contrasts["curve." + k] = curves[k]
    return {
        "seeds": list(SEEDS),
        "followup": list(SEEDS[1:]),
        "fits": {str(k): v for k, v in records.items()},
        "means": {k: float(v.mean()) for k, v in values.items()},
        "curves": {k: v.mean(0).tolist() for k, v in curves.items()},
        "intervals": paired_curves(contrasts, seed=BOOT, repeats=repeats),
    }


def study(
    root=b.SOURCE,
    out=OUT,
    device="cpu",
    *,
    cfg=Course(),
    capture=0,
    seeds=SEEDS,
    audit=False,
    resume=False,
    reproduce=False,
    repeats=32768,
):
    if (
        not seeds
        or set(seeds) - set(SEEDS)
        or len(set(seeds)) != len(seeds)
        or sum((audit, resume, reproduce)) > 1
    ):
        raise ValueError("Use distinct paired searches and one mode")
    records = {}
    assay = None
    for seed in seeds:
        t = monotonic()
        fit = b.a.SEEDS[SEEDS.index(seed)]
        w = b.bank(fit, root)
        settings = {
            "seed": seed,
            "probe_seed": seed + 100,
            "fit": fit,
            "config": asdict(cfg),
            "disk": {k: asdict(v) for k, v in b.a.TRACKS.items()},
            "ground": asdict(b.a.GROUND),
            "cover": asdict(b.a.COVER),
            "weights": w.tolist(),
            "columns": list(NAMES),
        }
        path = out / f"bouts-{seed}.json.gz"
        reuse = audit or reproduce or (resume and path.exists())
        if reuse:
            data = load(path)
            if data["settings"] != settings:
                raise ValueError("Changed physics, skills or learning settings")
        if not reuse or reproduce:
            if assay is None:
                assay = Assay(cfg, device, capture)
            raw = assay.evaluate(w, seed)
            if reproduce and data["results"] != raw:
                raise ValueError("Different life histories")
            data = {
                "settings": settings,
                "results": raw,
                "device": str(device),
                "capture": capture,
                "torch": str(torch.__version__),
            }
        row = inspect(data["results"], cfg)
        records[seed] = row
        if not reuse:
            save(path, data)
        m = row["metrics"]
        print(
            seed,
            "after",
            *(round(m[k + ".actor"], 4) for k in TYPES),
            "stay and switch",
            *(
                round(m[k + "." + arm + ".late.probability"], 4)
                for k in TYPES
                for arm in ("stay", "switch")
            ),
            "audit",
            round(row["error"], 8),
            "seconds",
            round(monotonic() - t, 1),
            flush=True,
        )
    if set(seeds) == set(SEEDS):
        result = estimates(records, repeats=repeats)
        path = out / "summary.json"
        if audit or reproduce:
            if load(path) != result:
                raise ValueError("Changed paired estimates")
        else:
            save(path, result)
        return result
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=b.SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("resume", "audit", "reproduce"):
        mode.add_argument("--" + flag, action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
