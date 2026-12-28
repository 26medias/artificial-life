"""Separate overwriting, passive loss and correction after misinformative meals."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from alife.analysis.estimates import paired_curves
from alife.core import Layout
from alife.experiments.archive import load, save
from alife.experiments.evaluate_observation import BOOT, TEST, means
from alife.experiments.observation import MODEL, ROOT, SEEDS, resident, restore_observer
from alife.experiments.observe_trials import WAIT, shorten
from alife.habitats.shared_patch import VISITOR, Patch, ports
from alife.learning.observation import batch, decision, expose, meals

LAGS = (0, 1, 2, 4, 8, 16)
BRANCHES = ("ordinary", "decay", "held", "restore")
CORRECTIONS = ("ordinary", "clear", "always", "no_feedback")


def wait_test(cfg, trial, draws, visitor, memory, points=LAGS):
    """During the added delay the body still samples fresh readings at full stores."""
    if cfg.wait != points[-1] or points[0] != 0:
        raise ValueError("Test the original and last waiting time")
    output = {k: [] for k in BRANCHES}
    states = dict.fromkeys(BRANCHES[:-1], memory)
    original = memory["field"]
    rho = visitor.field_memory.spec.retention
    zero = trial.layout.zeros(2)
    ports_at_test = ports(trial.fields, cfg.opening, VISITOR)
    helps = trial.fields["rich"].gather(-1, ports_at_test)
    for dt in range(cfg.wait + 1):
        if dt in points:
            restored = {**states["ordinary"], "field": original}
            for k, state in {**states, "restore": restored}.items():
                probe = decision(
                    visitor,
                    cfg,
                    trial.fields,
                    cfg.opening,
                    VISITOR,
                    zero,
                    state,
                    draws[cfg.opening, :, 1:],
                )
                p = (probe.signals["logits"].softmax(-1) * helps).sum(-1)
                a, b = state["field"].flatten(-2), original.flatten(-2)
                output[k].append(
                    torch.stack(
                        [p, a.norm(dim=-1), cosine_similarity(a, b, dim=-1)], -1
                    )
                )
        if dt >= cfg.wait:
            break
        tick = cfg.access + 1 + dt
        for k, state in states.items():
            updated = decision(
                visitor,
                cfg,
                trial.fields,
                tick,
                VISITOR,
                zero,
                state,
                draws[tick, :, 1:],
            ).memory
            if k != "ordinary":
                value = original if k == "held" else rho * state["field"]
                updated = {**updated, "field": value}
            states[k] = updated
    return {k: torch.stack(v)[:, :, 0].cpu() for k, v in output.items()}


def correction(key):
    if key not in CORRECTIONS:
        raise ValueError("Unknown correction")

    def apply(t, memory, report):
        if t and (key == "always" or (key == "clear" and t == 1)):
            memory = {**memory, "field": torch.zeros_like(memory["field"])}
        if t and key == "no_feedback":
            report = torch.zeros_like(report)
        return memory, report

    return apply


@torch.inference_mode()
def rerun(visitor, producer, seed, cfg, layout, reference):
    index = SEEDS.index(seed)
    long = replace(cfg, wait=WAIT)
    extended, more = batch(long, layout, TEST + index, "test")
    short, trial, draws = shorten(long, extended, more)
    if trial.fields["rich"][:, 0].tolist() != reference["rich"]:
        raise ValueError(
            "Different world assignment. Use the device of the original runs"
        )
    original = reference["actors"]["field"]
    checks = {}
    curves = {}
    for mode in ("full", "reverse"):
        seen = expose(short, trial, draws, producer, visitor, reverse=mode == "reverse")
        if mode == "full":
            traces = wait_test(long, extended, more, visitor, seen.memory)
            for j, k in [(0, "full"), (-1, "wait")]:
                if traces["ordinary"][j, :, 0].tolist() != original[k]["probability"]:
                    raise ValueError(f"Did not match original {k} choices")
            for k, x in traces.items():
                curves[k] = x.double().mean(1).tolist()
        tests = {}
        for kind in CORRECTIONS:
            outcome = meals(
                short, trial, draws, visitor, seen.memory, before=correction(kind)
            )
            choices = outcome["material"][:, :, 0].T.tolist()
            if kind == "ordinary" and choices != original[mode]["picked"]:
                raise ValueError("Different choices after replay")
            if outcome["beneficial"][0, :, 0].tolist() != original[mode]["probability"]:
                raise ValueError("Intervention changed the first meal")
            tests[kind] = choices
        checks[mode] = tests
    return {"curves": curves, "choices": checks}


def verify(data, reference, cfg, *, retention=0.96):
    mask = torch.as_tensor(reference["rich"])
    values = {}
    for key in BRANCHES:
        x = torch.as_tensor(data["curves"][key], dtype=torch.float64)
        if (
            x.shape != (len(LAGS), 3)
            or not x.isfinite().all()
            or x[:, 0].min() < 0
            or x[:, 0].max() > 1.000001
            or x[:, 1].min() < 0
            or x[:, 2].abs().max() > 1.00001
        ):
            raise ValueError("Invalid strength, angle or probability")
        if key != "ordinary":
            torch.testing.assert_close(
                x[0], torch.tensor(data["curves"]["ordinary"][0], dtype=torch.float64)
            )
            scale = (
                retention ** torch.as_tensor(LAGS, dtype=torch.float64)
                if key == "decay"
                else 1
            )
            torch.testing.assert_close(
                x[:, 1],
                torch.ones_like(x[:, 1]) * x[0, 1] * scale,
                atol=1e-6,
                rtol=1e-6,
            )
        values[key] = x[:, 0].tolist()
    for j, k in ((0, "full"), (-1, "wait")):
        p = torch.as_tensor(
            reference["actors"]["field"][k]["probability"], dtype=torch.float64
        )
        if abs(float(p.mean()) - values["ordinary"][j]) > 1e-12:
            raise ValueError("First meal probability differs from the original")
    tests = {}
    for mode in ("full", "reverse"):
        expected = torch.as_tensor(reference["actors"]["field"][mode]["picked"])
        for k in CORRECTIONS:
            x = torch.as_tensor(data["choices"][mode][k])
            if (
                x.shape != (len(mask), cfg.meals)
                or x.dtype != torch.long
                or x.min() < 0
                or x.max() >= cfg.sites
                or not x[:, 0].eq(expected[:, 0]).all()
                or (k == "ordinary" and not x.eq(expected).all())
            ):
                raise ValueError("Inconsistent sampled intakes")
            tests[mode + "_" + k] = mask.gather(1, x).double().mean(0).tolist()
    return {"probability": values, "matrix": data["curves"], "sampled": tests}


def study(root, teachers, out, device, *, seeds=SEEDS, audit=False):
    rows = []
    cfg = Patch()
    producer, digest = resident(teachers, MODEL, device)
    for seed in seeds:
        source = root / "evaluation" / f"exposure-{seed}.json.gz"
        fit = root / "policies" / f"field-{seed}.json.gz"
        visitor, settings = restore_observer(fit, "field", seed, device)
        ref = load(source)
        meta = ref["settings"]
        reference = ref["data"]["main"]
        hashes = [sha256(p.read_bytes()).hexdigest() for p in (source, fit)]
        if (
            meta["fit"] != seed
            or meta["source"][0] != digest
            or meta["source"][2] != hashes[1]
            or settings["source"] != digest
        ):
            raise ValueError("Different policy or previous run")
        path = out / f"memory-{seed}.json.gz"
        if audit:
            packet = load(path)
            if packet["sources"] != hashes:
                raise ValueError("Archive changed")
            data = packet["data"]
        else:
            layout = Layout(meta["worlds"], 1, torch.device(device))
            data = rerun(visitor, producer, seed, cfg, layout, reference)
        result = verify(
            data, reference, cfg, retention=visitor.field_memory.spec.retention
        )
        rows.append(result)
        if not audit:
            save(path, {"sources": hashes, "data": data})
        print(
            seed, [round(v[-1], 4) for v in result["probability"].values()], flush=True
        )
    paired = {}
    for label in ("probability", "sampled"):
        for k in rows[0][label]:
            base = (
                "ordinary" if label == "probability" else k.split("_")[0] + "_ordinary"
            )
            if k != base:
                paired[k] = torch.tensor(
                    [
                        [
                            a - b
                            for a, b in zip(r[label][k], r[label][base], strict=True)
                        ]
                        for r in rows
                    ],
                    dtype=torch.float64,
                )
    stats = paired_curves(paired, seed=BOOT, repeats=32768)
    summary = {
        "seeds": list(seeds),
        "ticks": list(LAGS),
        "fits": rows,
        "means": means(rows),
        "vs_ordinary": stats,
    }
    if tuple(seeds) == SEEDS:
        file = out / "summary.json"
        if audit:
            if load(file) != summary:
                raise ValueError("Derived summary differs")
        else:
            save(file, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--root", type=Path, default=Path("runs/observation"))
    p.add_argument("--teachers", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/observation/memory"))
    p.add_argument("--audit", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    study(**vars(p.parse_args()))
