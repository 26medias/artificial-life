"""Forecast consequences in paired lives that differ in the order of two events."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from alife.analysis.estimates import paired_curves
from alife.experiments import conflict as c
from alife.experiments.archive import load, save
from alife.experiments.evidence import MODES, SEEDS, TASK, Fit, measure, read, sequence
from alife.experiments.evidence_order import Ordered

LAWS = ("material", "motion")
ORDERS = ("shuffled", "original")
BOOT = 153151
TRAINING = Fit()


@dataclass(frozen=True)
class Assay:
    paired: int = 2048
    stream: int = 4096
    conflict_seed: int = 153101
    stream_seed: int = 153137
    change: int = 12

    def __post_init__(self):
        if min(self.paired, self.stream, self.change) < 1:
            raise ValueError("Use positive world and event counts")


def calibrated(material, speed):
    return measure(TASK, material, torch.cat([speed, torch.zeros_like(speed)], -1))


def acquire(probe, model, sign):
    """Write six private contacts, preserving matching outcomes in each pair."""
    layout = probe.data.layout
    state = model.initial(layout)
    for index in range(6):
        material, speed, gain = probe.event(index, sign)
        if not torch.equal(*gain.chunk(2)):
            raise ValueError("Mismatched feedback sequence")
        touch = calibrated(material, speed)
        value = torch.stack([gain, ~gain], -1).float()
        state = model.write(state, touch, value, layout.founders())
    return state


def questions(probe, sign):
    """Both histories see identical unfamiliar and familiar combinations."""
    sensory, expected = [], []
    for cue in c.TESTS:
        index = "AB".index(cue.material)
        material = probe.bank[:, index : index + 1] + probe.noise
        speed = probe.speeds[cue.speed].repeat(2, 1, 1)
        sensory.append(calibrated(material, speed))
        expected.append(
            [
                (sign == "positive") == condition
                for condition in (cue.material == "A", cue.speed == "fast")
            ]
        )
    return torch.stack(sensory, -2), torch.tensor(expected, dtype=torch.bool).T


def swap_scores(state):
    left, right = state["scores"].chunk(2)
    return {**state, "scores": torch.cat([right, left])}


def summarize_pair(pred, expected, worlds):
    gain = pred[..., 0].reshape(2, worlds, len(c.TESTS))
    correct = torch.where(expected[:, None], gain, 1 - gain).double()
    new = torch.tensor([not cue.familiar for cue in c.TESTS])
    return {
        name: {
            "crossed": row[:, new].mean().item(),
            "familiar": row[:, ~new].mean().item(),
            "loss": -row[:, new].log().mean().item(),
            "queries": row.mean(0).tolist(),
        }
        for name, row in zip(LAWS, correct, strict=True)
    }


@torch.inference_mode()
def histories(model, mode, assay):
    output = {}
    for order in ORDERS:
        table = []
        for flip in (False, True):
            probe = Ordered(
                assay.paired,
                "cpu",
                order,
                flip,
                receptor=TASK,
                seed=assay.conflict_seed,
            )
            for sign in c.SIGNS:
                state = acquire(probe, model, sign)
                x, expected = questions(probe, sign)
                if not torch.equal(*x.chunk(2)):
                    raise ValueError("Different visual questions in paired lives")
                arms = {"intact": (state, mode == "fixed")}
                if mode == "adaptive":
                    arms.update(flat=(state, True), swapped=(swap_scores(state), False))
                measurements = {}
                for name, (memory, fixed) in arms.items():
                    pred, _ = model(x, memory, fixed=fixed)
                    measurements[name] = summarize_pair(pred, expected, assay.paired)
                score = (
                    state["scores"]
                    if mode != "fixed"
                    else torch.zeros_like(state["scores"])
                )
                table.append(
                    {
                        "sign": sign,
                        "flip": flip,
                        "weights": [
                            x.double().mean((0, 1)).tolist()
                            for x in score.softmax(-1).chunk(2)
                        ],
                        "forecasts": measurements,
                    }
                )
        output[order] = table
    return output


@torch.inference_mode()
def streams(model, mode, assay):
    report = {}
    for i, law in enumerate(LAWS):
        cfg = replace(TASK, motion_probability=float(i))
        x, y, z = sequence(assay.stream_seed, 0, cfg, assay.stream, assay.change * 2)
        conditions = {}
        for reverse in (False, True):
            target = z.clone()
            if reverse:
                target[:, assay.change :] = target[:, assay.change :].flip(-1)
            correct, weights = [], []
            for a, b, t in zip(
                x.split(512), y.split(512), target.split(512), strict=True
            ):
                pred, _, w = model.predict_sequence(a, b, t, fixed=mode == "fixed")
                correct.append((pred * t).sum(-1).double())
                weights.append(w.double())
            p = torch.cat(correct)
            conditions["reversed" if reverse else "stable"] = {
                "assigned": p.mean(0).tolist(),
                "loss": (-p.log()).mean(0).tolist(),
                "weights": torch.cat(weights).mean(0).tolist(),
            }
        report[law] = conditions
    return report


def aggregate(data):
    if set(data) != set(MODES):
        raise ValueError("One matched record per architecture is required")
    values = {}
    for mode, record in data.items():
        for order, table in record["histories"].items():
            if len(table) != 4:
                raise ValueError("Test both speed assignments and both feedback signs")
            for arm in table[0]["forecasts"]:
                kind = mode if arm == "intact" else arm
                for key in ("crossed", "familiar", "loss"):
                    scores = [
                        [row["forecasts"][arm][law][key] for law in LAWS]
                        for row in table
                    ]
                    values[f"{order}.{key}.{kind}"] = (
                        torch.tensor(scores, dtype=torch.float64).mean(0).tolist()
                    )
        for law, rows in record["streams"].items():
            for condition, metrics in rows.items():
                for key in ("assigned", "loss"):
                    values[f"{law}.{condition}.{key}.{mode}"] = metrics[key]
    return values


def summarize(records):
    series = {
        k: torch.tensor([row[k] for row in records], dtype=torch.float64)
        for k in records[0]
    }
    contrasts = {}
    for k, values in series.items():
        prefix, group = k.rsplit(".", 1)
        if group != "adaptive":
            contrasts[k] = series[f"{prefix}.adaptive"] - values
    return {
        "fits": records,
        "laws": list(LAWS),
        "means": {k: v.mean(0).tolist() for k, v in series.items()},
        "adaptive_minus": paired_curves(contrasts, seed=BOOT, repeats=32768),
    }


def record(root, mode, seed, fit, assay):
    model = read(root, mode, seed, fit)
    return {
        "mode": mode,
        "seed": seed,
        "fit": asdict(fit),
        "assay": asdict(assay),
        "histories": histories(model, mode, assay),
        "streams": streams(model, mode, assay),
    }


def study(root, out, *, fit=TRAINING, assay=Assay(), seeds=SEEDS, audit=False):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need independent fit seeds")
    records = []
    for seed in seeds:
        data = {}
        for mode in MODES:
            item = record(root, mode, seed, fit, assay)
            path = out / f"{mode}-{seed}.json.gz"
            if audit:
                if item != load(path):
                    raise ValueError(f"Predictions differ for {mode} {seed}")
            else:
                save(path, item)
            data[mode] = item
        row = aggregate(data)
        records.append(row)
        print(
            seed,
            *(
                f"{k} " + " ".join(f"{x:.4f}" for x in row[f"shuffled.crossed.{k}"])
                for k in (*MODES, "flat", "swapped")
            ),
            flush=True,
        )
    report = {
        "seeds": list(seeds),
        "assay": asdict(assay),
        "fit": asdict(fit),
        **summarize(records),
    }
    path = out / "summary.json"
    if audit:
        if load(path) != report:
            raise ValueError("Summary differs from forecasts")
    else:
        save(path, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/evidence"))
    p.add_argument("--out", type=Path, default=Path("runs/evidence-eval"))
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
