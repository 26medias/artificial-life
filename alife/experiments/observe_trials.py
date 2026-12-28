"""Matched observation histories, changes of private state and delayed choices."""

from __future__ import annotations

from dataclasses import replace

import torch

from alife.habitats.shared_patch import RESIDENT, VISITOR, observe, ports, take
from alife.learning.observation import Trial, batch, expose, meals
from alife.neural.sites import at_site

CASES = (
    "full",
    "blank",
    "last",
    "early",
    "reverse",
    "random",
    "alternate",
    "reset",
    "wait",
    "wait_blank",
)
SWAPS = ("swap_field", "swap_other")
SOURCE = ("full", "reverse", "random", "alternate")
WAIT = 16


def shorten(cfg, trial, draws):
    """Remove only the extra observation frames, keeping the first and last draws."""
    if cfg.wait < 1:
        raise ValueError("Need at least one extra frame")
    cut = replace(cfg, wait=0)
    f = {**trial.fields}
    for k in ("order", "image"):
        f[k] = torch.cat([f[k][:, : cut.opening], f[k][:, cfg.opening :]], 1)
    draws = torch.cat([draws[: cut.opening], draws[cfg.opening :]], 0)
    return cut, Trial(f), draws


def demonstrate(cfg, trial, watched, *, reverse=False):
    """Rebuild the supply trace. A fixed comparator stores one last appearance."""
    fields = trial.fields
    picks = []
    for t, x in enumerate(watched.choices):
        picks.append(ports(fields, t, RESIDENT).gather(-1, x.unsqueeze(-1)))
        stock, _ = take(cfg, fields, t, x)
        fields = {**fields, "stock": stock}
    picked = torch.cat(picks, -1)
    good = fields["rich"].gather(-1, picked)
    expected = ~good if reverse else good
    if not torch.equal(watched.first.movedim(0, -1) > 0, expected):
        raise ValueError("First consumer feedback is inconsistent with its sampling")
    zero = trial.layout.zeros(2)
    last = observe(cfg, fields, cfg.access, VISITOR, zero)["sites"]
    close = last[..., -1].argmin(-1)
    cue = at_site(last[..., :-1], close)
    current = observe(cfg, trial.fields, cfg.opening, VISITOR, zero)["sites"]
    action = (current[..., :-1] - cue.unsqueeze(-2)).square().sum(-1).argmin(-1)
    rule = ports(trial.fields, cfg.opening, VISITOR).gather(-1, action.unsqueeze(-1))
    return {"picked": picked[:, 0].tolist(), "rule": rule[:, 0, 0].tolist()}


def transplant(first, other, part):
    if first.keys() != other.keys() or "field" not in first or part not in SWAPS:
        raise ValueError("Exchange the private matrix or the complementary state")
    return {
        k: (other if (k == "field") == (part == "swap_field") else first)[k]
        for k in first
    }


def measured(cfg, trial, draws, visitor, memory):
    log = meals(cfg, trial, draws, visitor, memory)
    # Each measurement concerns the material actually addressed through
    # that individual's local ordering of ports.
    rich = trial.fields["rich"].expand(-1, cfg.meals, -1)
    choices = log["material"][:, :, 0].T
    good = rich.gather(-1, choices.unsqueeze(-1))
    if not torch.equal(good, log["feedback"][..., 0].transpose(0, 1) > 0):
        raise ValueError("Visitor outcomes do not follow the sampled materials")
    return {
        "probability": log["beneficial"][0, :, 0].tolist(),
        "picked": choices.tolist(),
    }


@torch.inference_mode()
def compare(cfg, layout, seed, residents, visitors, *, wide=False):
    if wide:
        cfg = replace(cfg, sites=6)
        trial, draws = batch(cfg, layout, seed, "six")
    else:
        long = replace(cfg, wait=WAIT)
        extended, more = batch(long, layout, seed, "test")
        cfg, trial, draws = shorten(long, extended, more)
    teacher, alternate = residents
    source = {}
    rows = {}
    for method, visitor in visitors.items():
        out = {}
        watches = {}
        for treatment in ("full", "blank") if wide else CASES[:7]:
            actor = alternate if treatment == "alternate" else teacher
            visibility = (
                treatment if treatment in ("blank", "last", "early") else "full"
            )
            session = expose(
                cfg,
                trial,
                draws,
                actor,
                visitor,
                visibility=visibility,
                reverse=treatment == "reverse",
                random=treatment == "random",
            )
            if treatment in SOURCE:
                record = demonstrate(
                    cfg, trial, session, reverse=treatment == "reverse"
                )
                if source.setdefault(treatment, record) != record:
                    raise ValueError("Visitor influenced an earlier request")
            elif not torch.equal(session.choices, watches["full"].choices):
                raise ValueError("Sensory masking changed the resident's path")
            watches[treatment] = session
            out[treatment] = measured(cfg, trial, draws, visitor, session.memory)
        if not wide:
            out["reset"] = measured(
                cfg, trial, draws, visitor, visitor.initial(layout, {})
            )
            if method == "field":
                for k in SWAPS:
                    private = transplant(
                        watches["full"].memory, watches["reverse"].memory, k
                    )
                    out[k] = measured(cfg, trial, draws, visitor, private)
            for control in ("full", "blank"):
                after = expose(
                    long, extended, more, teacher, visitor, visibility=control
                )
                if not torch.equal(after.choices, watches[control].choices):
                    raise ValueError("Inserted delay changed prior choices")
                k = "wait" if control == "full" else "wait_blank"
                out[k] = measured(long, extended, more, visitor, after.memory)
        rows[method] = out
    return {
        "rich": trial.fields["rich"][:, 0].tolist(),
        "sources": source,
        "actors": rows,
    }


def check(cfg, data, worlds, methods, *, wide=False):
    """Reduce all rows within one fit and re-score choices from the hidden effects."""
    n = 6 if wide else cfg.sites
    mask = torch.as_tensor(data["rich"])
    if (
        mask.shape != (worlds, n)
        or mask.dtype != torch.bool
        or not mask.sum(-1).eq(n // 2).all()
    ):
        raise ValueError("Every world needs one balanced assignment")

    def beneficial(x, t):
        v = torch.as_tensor(x)
        if (
            v.shape != (worlds, t)
            or v.dtype != torch.long
            or v.min() < 0
            or v.max() >= n
        ):
            raise ValueError("Missing or invalid material choice")
        return mask.gather(1, v)

    source = {}
    expect = {"full"} if wide else set(SOURCE)
    if set(data["sources"]) != expect or set(data["actors"]) != set(methods):
        raise ValueError("Missing sources or visitors")
    for key, item in data["sources"].items():
        good = beneficial(item["picked"], cfg.access)
        hits = ~good if key == "reverse" else good
        rule = beneficial([[v] for v in item["rule"]], 1)
        source[key] = {
            "resident": hits.double().mean(0).tolist(),
            "rule": float(rule.double().mean()),
        }
    results = {}
    for method, rows in data["actors"].items():
        branches = {"full", "blank"} if wide else set(CASES)
        if not wide and method == "field":
            branches.update(SWAPS)
        if set(rows) != branches:
            raise ValueError("Missing interventions")
        measurements = {}
        for k, v in rows.items():
            actual = beneficial(v["picked"], cfg.meals)
            p = torch.as_tensor(v["probability"], dtype=torch.float64)
            if (
                p.shape != (worlds,)
                or not p.isfinite().all()
                or p.min() < 0
                or p.max() > 1.000001
            ):
                raise ValueError("Invalid choice probability")
            measurements[k] = {
                "first": float(p.mean()),
                "sampled": actual.double().mean(0).tolist(),
                "net": float(actual.double().mean() * 2 - 1),
            }
        results[method] = measurements
    return {"sources": source, "actors": results}
