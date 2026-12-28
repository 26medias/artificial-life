"""Replay each individual's real receptor stream through multiple private readers."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.contacts import Capture
from alife.analysis.estimates import paired_curves
from alife.experiments import relearning as x
from alife.experiments.archive import load, save
from alife.experiments.revision import CHANGES, LAWS
from alife.learning.encounters import Course

BASE = x.Assay(world_seed=157137)
MODES = ("leaky", "direct", "constant")
BOOT = 157151
SEEDS = x.a.SEEDS
COVERAGE = ("gain", "harm", "events", "mixed", "spectra", "speeds", "outcomes")


def describe(history, task, start):
    """An observer counts cue coverage. Mixed readings do not identify a surface.

    Effects from the previous half can arrive on its successor's first tick.
    Include them in the memory and exclude them from this half's new evidence.
    """
    times = history.tick[:, 0].flatten(1, 2)
    reading = history.readings[:, 0].flatten(1, 2)
    effect = history.feedback[:, 0].flatten(1, 2)
    new = times > start
    count = effect.sum(-1)
    clean = new & (count == 1)
    spectra = reading[..., : task.channels]
    same = (spectra[:, None] == spectra[:, :, None]).all(-1)
    earlier = (same & clean[:, None]).tril(diagonal=-1).any(-1)
    different = (clean & ~earlier).sum(-1)
    boundary = ((task.fast + task.slow) * 0.5 - task.speed_zero) / task.speed_scale
    fast = reading[..., task.channels] > boundary
    low = (clean & ~fast).any(-1)
    high = (clean & fast).any(-1)
    gain, harm = (effect * new.unsqueeze(-1)).sum(1).long().unbind(-1)
    return torch.stack(
        (
            gain,
            harm,
            new.sum(-1),
            (new & (count > 1)).sum(-1),
            different,
            low & high,
            (gain > 0) & (harm > 0),
        ),
        -1,
    )


def replay(history, probe, readers, initial=None):
    """None of the readers chooses an action or contributes to the next input."""
    end = {}
    curves = {}
    for name, model in readers.items():
        start = None if initial is None else initial[name]
        losses = []
        for state in history.replay(model.memory, initial=start):
            losses.append(probe.evaluate(model, state))
        end[name] = state
        curves[name] = (torch.stack(losses, 1) * x.SCALE).round().long()
    return end, curves


def observe(course, models, gatherer, assay, state, draws, query, offset, initial=None):
    capture = Capture()
    after, ledger, action = x.phase(
        course, models[gatherer], assay, state, draws, query, offset, capture=capture
    )
    history = capture.history(assay.block)
    end, curves = replay(history, query, models, initial)
    counter = describe(history, course.cfg, offset)
    data = {
        "trajectory": ledger.cpu().tolist(),
        "coverage": counter.cpu().tolist(),
        "readers": {k: v.cpu().tolist() for k, v in curves.items()},
    }
    return after, end, action, data


@torch.inference_mode()
def measure(models, assay, device):
    scenes, probes, draws = x.scenes(assay, device)
    output = {}
    for law in LAWS:
        data = scenes[law]
        course = Course(assay.task(law), device)
        fields, body = course.initial(data)
        for name, model in models.items():
            state = x.State(fields, body, model.initial(data.layout, {}))
            mid, memory, _, before = observe(
                course, models, name, assay, state, draws, probes[law], 0
            )
            output[f"{name}.{law}.before"] = before
            for change in CHANGES:
                fork, unseen = x.branch(mid, assay, law, change, scenes, probes)
                _, _, first, results = observe(
                    course,
                    models,
                    name,
                    assay,
                    fork,
                    draws,
                    unseen,
                    assay.boundary,
                    memory,
                )
                if change == "stable":
                    common = first
                elif not torch.equal(first, common):
                    raise ValueError("Different actions at the hidden change")
                output[f"{name}.{law}.{change}"] = results
    return output


def score(data, assay):
    expected = {
        f"{name}.{law}.{change}"
        for name in MODES
        for law in LAWS
        for change in ("before", *CHANGES)
    }
    if set(data) != expected:
        raise ValueError("Incomplete set of histories")
    values = {}
    max_error = 0
    for gatherer in MODES:
        trajectories = {
            law: {
                k: data[f"{gatherer}.{law}.{k}"]["trajectory"]
                for k in ("before", *CHANGES)
            }
            for law in LAWS
        }
        x.scores(trajectories, assay)
        for law in LAWS:
            for case in ("before", *CHANGES):
                key = f"{gatherer}.{law}.{case}"
                entry = data[key]
                row = torch.tensor(entry["trajectory"])
                count = torch.tensor(entry["coverage"])
                if (
                    count.dtype != torch.long
                    or count.shape != (assay.lives, len(COVERAGE))
                    or count.min() < 0
                    or set(entry["readers"]) != set(MODES)
                ):
                    raise ValueError("Invalid coverage or readers")
                gain, harm, events, mixed, spectra, speeds, outcomes = count.unbind(-1)
                missing = row[:, :, :2].sum(1) - count[:, :2]
                if (
                    (missing < 0).any()
                    or (missing.sum(-1) > x.a.TASK.surfaces).any()
                    or (events + mixed > gain + harm).any()
                    or (mixed > events).any()
                    or (spectra > events - mixed).any()
                    or (spectra > x.a.TASK.materials).any()
                    or (speeds > 1).any()
                    or (2 * speeds > events - mixed).any()
                    or not torch.equal(outcomes, ((gain > 0) & (harm > 0)).long())
                ):
                    raise ValueError("Coverage is inconsistent with observed contacts")
                for i, metric in enumerate(COVERAGE):
                    values[f"{key}.{metric}"] = count[:, i].double().mean().item()
                for reader, output in entry["readers"].items():
                    loss = torch.tensor(output)
                    if (
                        loss.shape != row.shape[:2]
                        or loss.dtype != torch.long
                        or loss.min() < 0
                        or loss.max() > 10 * x.SCALE
                    ):
                        raise ValueError("Invalid query loss")
                    if gatherer == reader:
                        error = (loss - row[:, :, 3]).abs().max().item()
                        if error:
                            raise ValueError(f"Own replay failed by {error} millionths")
                        max_error = max(max_error, error)
                    values[f"{key}.{reader}"] = loss.double().mean().item() / x.SCALE
    return aggregate(values, max_error)


def decompose(ll, ld, dl, dd):
    """Indices are gatherer first, reader second. Lower loss is better."""
    collection = ((dl - ll) + (dd - ld)) / 2
    interpretation = ((ld - ll) + (dd - dl)) / 2
    overall = dd - ll
    if abs(collection + interpretation - overall) > 1e-10:
        raise ValueError("Nonadditive decomposition")
    return {
        "collection": collection,
        "interpretation": interpretation,
        "interaction": (dd - ld) - (dl - ll),
        "own": overall,
    }


def aggregate(values, max_error):
    row = {**values, "max_error": max_error}
    for label, cases in (("stable", ("stable",)), ("changed", ("reverse", "switch"))):
        for name in MODES:
            for metric in (*MODES, *COVERAGE):
                sample = [
                    values[f"{name}.{law}.{change}.{metric}"]
                    for law in LAWS
                    for change in cases
                ]
                row[f"{name}.mean.{label}.{metric}"] = sum(sample) / len(sample)
    for group in (
        "mean.changed",
        "mean.stable",
        *(f"{law}.{change}" for law in LAWS for change in CHANGES),
    ):
        effects = decompose(
            *(
                row[f"{gather}.{group}.{reader}"]
                for gather in MODES[:2]
                for reader in MODES[:2]
            )
        )
        row.update({f"{group}.{k}": v for k, v in effects.items()})
    return row


def summarize(records):
    values = {k: [[row[k]] for row in records] for k in records[0]}
    return {
        "means": {
            k: sum(x[0] for x in series) / len(series) for k, series in values.items()
        },
        "effects": paired_curves(
            {
                k: v
                for k, v in values.items()
                if k.split(".")[-1]
                in ("collection", "interpretation", "interaction", "own")
            },
            seed=BOOT,
            repeats=32768,
        ),
    }


def study(
    root, out, device="cpu", *, assay=BASE, seeds=SEEDS, resume=False, audit=False
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use independent training fits")
    records = []
    for seed in seeds:
        path = out / f"{seed}.json.gz"
        settings = {
            "seed": seed,
            "assay": asdict(assay),
            "coverage": list(COVERAGE),
            "actors": {k: x.settings(root, seed, k, assay) for k in MODES},
        }
        clock = monotonic()
        existing = audit or (resume and path.exists())
        if existing:
            data = load(path)
            if data["settings"] != settings:
                raise ValueError("Different histories or readers in archive")
        else:
            models = {k: x.assemble(root, seed, k, device) for k in MODES}
            data = {"settings": settings, "lives": measure(models, assay, device)}
        row = score(data["lives"], assay)
        if not existing:
            save(path, data)
        print(
            seed,
            "error",
            row["max_error"],
            *(
                f"{k} {row['mean.changed.' + k]:.5f}"
                for k in ("collection", "interpretation", "own")
            ),
            "seconds",
            round(monotonic() - clock, 1),
            flush=True,
        )
        records.append(row)
    if tuple(seeds) == SEEDS:
        report = {
            "seeds": list(seeds),
            "assay": asdict(assay),
            "fits": records,
            "pilot": records[0],
            "main": summarize(records[1:]),
        }
        path = out / "summary.json"
        if audit:
            if load(path) != report:
                raise ValueError("Summary differs from the recorded lives")
        else:
            save(path, report)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=x.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("runs/sampling"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
