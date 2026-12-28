"""Measure contact, radial action and free return after private forecasts."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch

from alife.analysis.estimates import paired_curves
from alife.core import Layout
from alife.experiments import anticipation as a
from alife.experiments import conflict as c
from alife.experiments.archive import load, save
from alife.experiments.evaluate_evidence import LAWS, swap_scores
from alife.experiments.evaluate_navigation import free, ledger_metrics
from alife.experiments.evidence_order import Ordered, names
from alife.learning.encounters import Course, batch

BOOT = 154151
BRANCHES = ("intact", "flat", "swapped", "no_recall", "invert", "no_regulation")
WORLDS = ("stable", "reversal", "drift")
BLOCKS = ("no_recall", "no_regulation")
SCALE = 10000


@dataclass(frozen=True)
class Assay:
    pairs: int = 1024
    lives: int = 2048
    paired_seed: int = 154101
    free_seed: int = 154137

    def __post_init__(self):
        if self.pairs < 1 or self.lives < 2:
            raise ValueError("Need a pair and at least two free lives")


def condition(history, arm):
    """Branch only after the six exposures, keeping the scene and body."""
    if arm not in BRANCHES:
        raise ValueError("Unknown change of memory")
    state = history.memory
    if arm == "swapped":
        state = swap_scores(state)
    elif arm == "flat":
        state = {**state, "scores": torch.zeros_like(state["scores"])}
    elif arm == "no_regulation":
        state = {
            **state,
            "pool": torch.zeros_like(state["pool"]),
            "drive": torch.zeros_like(state["drive"]),
        }
    return replace(history, memory=state)


def branches(mode):
    return BRANCHES if mode == "adaptive" else ("intact",)


@torch.inference_mode()
def record_pair(model, mode, assay, device):
    """Encode integer time through first contact and expected initial propulsion."""
    result = {arm: [] for arm in branches(mode)}
    for flip in (False, True):
        probe = Ordered(
            assay.pairs,
            device,
            "shuffled",
            flip,
            receptor=a.TASK,
            seed=assay.paired_seed,
        )
        for arm in result:
            result[arm].append({})
        for sign in c.SIGNS:
            history = probe.learn(model, sign)
            if mode != "original" and not history.memory["valid"].sum(-1).eq(6).all():
                raise ValueError("Expected six contacts in the private store")
            for arm in result:
                changed = condition(history, arm)
                intervention = arm if arm in BLOCKS else "intact"
                if arm == "invert":
                    model.invert = True
                try:
                    for cue in c.TESTS:
                        row = probe.run(model, changed, cue, intervention=intervention)
                        key = f"{sign}.{cue.material}.{cue.speed}"
                        result[arm][-1][key] = {
                            "time": row["time"].long().tolist(),
                            "radial": (row["radial"] * SCALE).round().long().tolist(),
                        }
                finally:
                    if arm == "invert":
                        model.invert = False
    return result


def paired_scores(rows, assay):
    """First aggregate the two polarities and crossed queries within each law."""
    expected = {k for _, _, k in names()}
    if len(rows) != 2 or any(set(row) != expected for row in rows):
        raise ValueError("Missing speed assignment or contact response")
    samples = {}
    for row in rows:
        for sign, cue, key in names():
            data = row[key]
            t = torch.tensor(data["time"])
            r = torch.tensor(data["radial"])
            if (
                t.shape != (2, assay.pairs)
                or t.dtype != torch.long
                or r.shape != t.shape
                or r.dtype != torch.long
                or t.min() < 1
                or t.max() > Ordered.horizon + 1
                or r.abs().max() > SCALE
            ):
                raise ValueError("Invalid action or contact report")
            material = cue.material == "A"
            fast = cue.speed == "fast"
            familiarity = "familiar" if cue.familiar else "crossed"
            for i, law in enumerate(LAWS):
                wanted = (sign == "positive") == (material if i == 0 else fast)
                action = "gain" if wanted else "injury"
                for measure, value in (
                    ("contact", (t[i] <= Ordered.horizon).double().mean()),
                    ("radial", r[i].double().mean() / SCALE),
                ):
                    name = f"{law}.{familiarity}.{measure}"
                    samples.setdefault(name, {"gain": [], "injury": []})[action].append(
                        value
                    )
    out = {}
    for name, groups in samples.items():
        if any(len(v) != 4 for v in groups.values()):
            raise ValueError("Need four paired responses to each type of return")
        for key, values in groups.items():
            out[f"{name}.{key}"] = torch.stack(values).mean().item()
        out[name] = out[name + ".gain"] - out[name + ".injury"]
    return out


def physical(law, case):
    if law not in LAWS or case not in WORLDS + BLOCKS:
        raise ValueError("Undeclared free movement trial")
    return replace(
        a.TASK,
        motion_probability=float(law == "motion"),
        reverse=case == "reversal",
        aim=case != "drift",
    )


def free_cases(mode):
    return WORLDS + (BLOCKS if mode == "adaptive" else ())


@torch.inference_mode()
def record_free(model, mode, assay, device):
    ledgers = {}
    layout = Layout(assay.lives, 1, torch.device("cpu"))
    for law in LAWS:
        for case in free_cases(mode):
            cfg = physical(law, case)
            data, draws = batch(cfg, layout, assay.free_seed, 0)
            arm = case if case in BLOCKS else "intact"
            _, ledger = free(
                model, Course(cfg, device), data.to(device), draws.to(device), arm=arm
            )
            ledgers[f"{law}.{case}"] = ledger.tolist()
    return ledgers


def score(item, mode, assay):
    raw = item["paired"]
    if set(raw) != set(branches(mode)):
        raise ValueError("Wrong memory branches")
    results = {"pair": {name: paired_scores(rows, assay) for name, rows in raw.items()}}
    ledger = item["lives"]
    keys = {f"{law}.{case}" for law in LAWS for case in free_cases(mode)}
    if set(ledger) != keys:
        raise ValueError("Incomplete set of unforced lives")
    trials = {}
    for law in LAWS:
        for case in free_cases(mode):
            cfg = physical(law, case)
            data = torch.tensor(ledger[f"{law}.{case}"])
            if (
                data.shape != (assay.lives, 3)
                or data.dtype != torch.long
                or data.min() < 0
                or data[:, 2].max() > cfg.steps
                or data[:, :2].sum(-1).max() > cfg.surfaces + cfg.releases - 1
            ):
                raise ValueError("Invalid number of contacts or moves")
            trials[f"{law}.{case}"] = ledger_metrics(data, cfg)
    for case in free_cases(mode):
        trials[f"mean.{case}"] = {
            k: sum(trials[f"{law}.{case}"][k] for law in LAWS) / 2
            for k in ("net", "gain", "harm", "active", "no_harm")
        }
    results["free"] = trials
    return results


def flatten(results):
    row = {}
    for mode, summary in results.items():
        for arm, metrics in summary["pair"].items():
            key = mode if arm == "intact" else arm
            row.update({f"pair.{m}.{key}": value for m, value in metrics.items()})
        for trial, metrics in summary["free"].items():
            law, case = trial.split(".")
            tag = case if case in BLOCKS else mode
            group = "stable" if case in BLOCKS else case
            row.update(
                {
                    f"free.{law}.{group}.{m}.{tag}": v
                    for m, v in metrics.items()
                    if m != "se"
                }
            )
    return row


def summarize(records):
    rows = [flatten(row) for row in records]
    metrics = list(rows[0])
    values = {
        k: torch.tensor([row[k] for row in rows], dtype=torch.float64) for k in metrics
    }
    contrasts = {}
    for name, x in values.items():
        key, mode = name.rsplit(".", 1)
        if mode != "adaptive":
            contrasts[name] = (values[f"{key}.adaptive"] - x)[:, None]
    curves = paired_curves(contrasts, seed=BOOT, repeats=32768)
    return {
        "fits": rows,
        "means": {k: x.mean().item() for k, x in values.items()},
        "adaptive_minus": {
            name: {field: val[0] for field, val in item.items()}
            for name, item in curves["estimates"].items()
        },
        "bootstrap_seed": BOOT,
        "repeats": 32768,
    }


def study(
    root,
    out,
    device="cpu",
    *,
    seeds=a.SEEDS,
    modes=a.MODES,
    assay=Assay(),
    resume=False,
    audit=False,
):
    if (
        not seeds
        or not modes
        or len(set(seeds)) != len(seeds)
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Use distinct training seeds and conditions")
    records = []
    start = monotonic()
    for seed in seeds:
        results = {}
        for mode in modes:
            path = out / f"{mode}-{seed}.json.gz"
            source = root / path.name
            settings = {
                "seed": seed,
                "mode": mode,
                "assay": asdict(assay),
                "source": hashlib.sha256(source.read_bytes()).hexdigest(),
                "radial_scale": SCALE,
            }
            reuse = audit or (resume and path.exists())
            model = a.read(root, mode, seed, device="cpu" if reuse else device)
            if reuse:
                item = load(path)
                if item["settings"] != settings:
                    raise ValueError("Wrong source weights or measurements")
            else:
                item = {
                    "settings": settings,
                    "paired": record_pair(model, mode, assay, device),
                    "lives": record_free(model, mode, assay, device),
                    "device": str(device),
                    "torch": str(torch.__version__),
                }
            result = score(item, mode, assay)
            if not reuse:
                save(path, item)
            results[mode] = result
            print(
                seed,
                mode,
                "novel contact",
                *(
                    round(result["pair"]["intact"][f"{law}.crossed.contact"], 4)
                    for law in LAWS
                ),
                "net",
                *(round(result["free"][f"{law}.stable"]["net"], 4) for law in LAWS),
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        records.append(results)
    if tuple(modes) != a.MODES:
        return records
    report = {"seeds": list(seeds), "assay": asdict(assay), **summarize(records)}
    if tuple(seeds) == a.SEEDS and assay == Assay():
        path = out / "summary.json"
        if audit:
            if load(path) != report:
                raise ValueError("Contrasts differ from outcomes")
        else:
            save(path, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/anticipation"))
    p.add_argument("--out", type=Path, default=Path("runs/anticipation-eval"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, choices=a.SEEDS, default=a.SEEDS)
    p.add_argument("--modes", nargs="+", choices=a.MODES, default=a.MODES)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
