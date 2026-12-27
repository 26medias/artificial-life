"""Held-out free behavior and paired sensory conditioning in a continuous world."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from alife.core import Layout
from alife.experiments.approach import PROBE_SEED, Probe, suite
from alife.experiments.evaluate_adaptation import describe
from alife.experiments.navigation import METHODS, SEEDS, read
from alife.habitats.encounters import Passage
from alife.learning.encounters import Course, batch

FREE_SEED = 514307
BASELINES = ("rest", "random")


def cases():
    cfg = Passage()
    return {
        "standard": cfg,
        "drift": replace(cfg, aim=False),
        "reversal": replace(cfg, reverse=True),
        "unpredictable": replace(cfg, unpredictable=True),
        "inertia": replace(cfg, inertia=0.65),
        "fatigue": replace(cfg, fatigue=0.6),
        "slow_motor": replace(cfg, thrust=0.04),
        "half_rays": replace(cfg, rays=16),
        "double_rays": replace(cfg, rays=64),
        "crowded": replace(cfg, surfaces=10),
        "diverse": replace(cfg, materials=12),
        "noise": replace(cfg, optical_noise=0.25),
    }


def controls(modular):
    names = [
        "reset",
        "misaligned",
        "no_motion",
        "no_spectrum",
        "no_feedback",
        "no_working",
        "no_vision",
    ]
    if modular:
        names.extend(["no_binding", "no_recall", "no_plasticity", "no_regulation"])
    return names


def test_batch(cfg, worlds, device):
    data, draw = batch(cfg, Layout(worlds, 1, torch.device("cpu")), FREE_SEED, 0)
    return data.to(device), draw.to(device)


@torch.no_grad()
def free(model, course, data, draws, *, arm="intact"):
    if arm in BASELINES:
        fields, body = course.initial(data)
        events = []
        for i, q in enumerate(draws):
            choice = (q * (9 if arm == "random" else 0)).long()
            fields, body, out = course.advance(fields, body, {"motor": choice}, i)
            events.append(out)
        net, touch, effort = [
            torch.stack([e[k] for e in events]) for k in ("net", "touch", "effort")
        ]
    else:
        trip = course.run(model, data, draws, intervention=arm)
        net, touch, effort = trip.rewards, trip.contacts, trip.effort
    gain, harm = touch.unbind(-1)
    ledger = (
        torch.stack([gain.sum(0), harm.sum(0), effort.sum(0)], -1)
        .squeeze(1)
        .int()
        .cpu()
    )
    summary = ledger_metrics(ledger, course.cfg)
    summary["curve"] = net.mean((1, 2)).tolist()
    return summary, ledger


def ledger_metrics(ledger, cfg):
    rates = ledger.double()
    gain, harm, moves = rates.unbind(-1)
    net = gain - harm - cfg.cost * moves
    return {
        "net": net.mean().item(),
        "gain": gain.mean().item(),
        "harm": harm.mean().item(),
        "active": (moves.mean() / cfg.steps).item(),
        "no_harm": (harm == 0).double().mean().item(),
        "se": (net.std() / len(net) ** 0.5).item(),
    }


def aggregate(rows):
    result = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        fits = [r for r in rows if r["method"] == method]
        metrics = {}
        for key in ("cases", "controls", "probe"):
            section = {}
            for name, measures in fits[0][key].items():
                section[name] = {}
                for measure in measures:
                    if measure == "curve":
                        continue
                    values = [r[key][name][measure] for r in fits]
                    if key == "probe":
                        section[name][measure] = {
                            z: describe([v[z] for v in values])
                            for z in ("after_gain", "after_harm", "difference")
                        }
                    else:
                        section[name][measure] = describe(values)
            metrics[key] = section
        metrics["intact_minus_control"] = {
            arm: describe(
                [
                    r["cases"]["standard"]["net"] - r["controls"][arm]["net"]
                    for r in fits
                ]
            )
            for arm in fits[0]["controls"]
        }
        result[method] = metrics
    return result


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if path.suffix == ".gz":
        text = gzip.compress(text, mtime=0)
    pending = path.with_suffix(".pending")
    pending.write_bytes(text)
    pending.replace(path)


def evaluate(path, device, configs, batches, probe, *, diagnostics=True):
    brain, report = read(path, device)
    seed = report["seed"]
    method = report["method"]
    row = {"seed": seed, "method": method, "cases": {}, "controls": {}}
    ledgers = {"cases": {}, "controls": {}}
    for name, cfg in configs.items():
        actor = (
            brain
            if cfg.rays == brain.spec.rays
            else read(path, device, rays=cfg.rays)[0]
        )
        measurement, raw = free(actor, Course(cfg, device), *batches[name])
        ledgers["cases"][name] = raw.tolist()
        row["cases"][name] = measurement
    if diagnostics:
        for arm in controls(brain.spec.modular):
            measurement, raw = free(
                brain,
                Course(configs["standard"], device),
                *batches["standard"],
                arm=arm,
            )
            ledgers["controls"][arm] = raw.tolist()
            row["controls"][arm] = measurement
    row["probe"], traces = suite(probe, brain, diagnostics=diagnostics)
    ledgers["probe"] = {
        name: {
            k: values[k].cpu().tolist()
            for k in ("contact", "time", "radial", "transverse", "rest")
        }
        for name, values in traces.items()
    }
    print(
        seed,
        method,
        "free",
        round(row["cases"]["standard"]["net"], 4),
        "contact contrast",
        *[
            round(row["probe"][k]["contact"]["difference"], 4)
            for k in ("familiar_8", "novel_8", "specificity")
        ],
        flush=True,
    )
    return row, ledgers


def study(root, out, worlds, device, *, methods=METHODS, seeds=SEEDS, diagnostics=True):
    if worlds < 2:
        raise ValueError("Need two or more worlds for standard errors")
    cfgs = cases() if diagnostics else {"standard": Passage()}
    batches = {k: test_batch(v, worlds, device) for k, v in cfgs.items()}
    probe = Probe(worlds, device)
    refs = {}
    for name, cfg in cfgs.items():
        refs[name] = {}
        for arm in BASELINES:
            info, _ = free(None, Course(cfg, device), *batches[name], arm=arm)
            refs[name][arm] = info
    rows = []
    for seed in seeds:
        for method in methods:
            code = f"{method}-{seed}"
            row, ledgers = evaluate(
                root / (code + ".json.gz"),
                device,
                cfgs,
                batches,
                probe,
                diagnostics=diagnostics,
            )
            if row["seed"] != seed or row["method"] != method:
                raise ValueError("Mismatched policy file")
            save(out / (code + ".json.gz"), ledgers)
            rows.append(row)
    report = {
        "worlds": worlds,
        "free_seed": FREE_SEED,
        "probe_seed": PROBE_SEED,
        "device": str(device),
        "torch": str(torch.__version__),
        "configs": {k: asdict(v) for k, v in cfgs.items()},
        "references": refs,
        "columns": ["gain", "harm", "moves"],
        "records": rows,
        "summary": aggregate(rows),
    }
    save(out / "summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/navigation"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--out", type=Path, default=Path("runs/navigation-eval"))
    p.add_argument(
        "--primary", action="store_true", help="Omit transfer and ablation cases"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    study(
        args.root,
        args.out,
        args.worlds,
        args.device,
        methods=args.methods,
        seeds=args.seeds,
        diagnostics=not args.primary,
    )
