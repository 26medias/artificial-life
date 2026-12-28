"""Test whether a trained controller buys a useful second look, and where."""

from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from alife.analysis.estimates import paired_curves
from alife.core import RandomStream
from alife.experiments import aperture as fit
from alife.experiments.archive import load, save
from alife.habitats import aperture as ap
from alife.habitats import optics as o

CFG, EYE = fit.CAMERA, fit.EYE
PRICES = (0.0, 0.01, 0.03, 0.06, 0.12)
MAIN = 0.03
MIX = {"ordinary": 2 / 3, "clear": 1 / 6, "clutter": 1 / 6}
BOOT = 160151
TRAINING = fit.Schedule()


@dataclass(frozen=True)
class Assay:
    ordinary: int = 8192
    pairs: int = 4096
    fixed: int = 2048
    block: int = 256
    ordinary_seed: int = 160101
    pair_seed: int = 160113
    fixed_seed: int = 160127
    permutation_seed: int = 160133

    def __post_init__(self):
        if self.block < 2 or any(
            n < self.block or n % self.block
            for n in (self.ordinary, self.pairs, self.fixed)
        ):
            raise ValueError(
                "Permutation controls need whole blocks of at least two scenes"
            )


@dataclass(frozen=True)
class Predictions:
    gains: torch.Tensor
    logits: torch.Tensor
    reversed_logits: torch.Tensor
    contact: torch.Tensor
    center: torch.Tensor
    views: torch.Tensor


def evaluate_options(model, chooser, images):
    """Only the four centered images are available to the decision circuit."""
    latent = model.encode(fit.before(images))
    contact = model.contact(latent)
    axes = EYE.positions(images)[1:] / EYE.radius
    alternatives = ap.joints(axes, images.shape[-2])
    return torch.stack(
        [chooser(latent, contact, p.expand_as(latent[..., :2])) for p in alternatives],
        -1,
    )


def odds(model, x):
    raw = model.contact(model.encode(x)).double()
    return raw.flatten(-2).logsumexp(-1) - math.log(raw.shape[-1] * raw.shape[-2])


@torch.no_grad()
def measure(model, chooser, scene):
    """Read additional views for counterfactual scores only after valuation."""
    first = o.camera(CFG, scene)
    gains = evaluate_options(model, chooser, first)
    where = EYE.positions(first)[None].expand(len(first), -1, -1)
    views = ap.read(CFG, scene, where)
    if not torch.equal(views[:, 0], first[:, -1]):
        raise ValueError("The centered reading changed when sampling alternatives")
    control = where / EYE.radius
    history = first[:, None].expand(-1, where.shape[1], -1, -1, -1)
    correct = ap.stack(history, views, control)
    reversed_input = ap.stack(history, views, -control)
    actual = o.skin(CFG, scene)[0].gt(0)
    logits = odds(model, correct)
    inverted = odds(model, reversed_input)
    if not torch.equal(logits[:, 0], inverted[:, 0]):
        raise ValueError("Reversing zero displacement changed the centered prediction")
    return Predictions(gains, logits, inverted, actual, first, views)


def alternatives(sample, price, permutation):
    chosen = fit.ViewValue.choose(sample.gains, price)
    rest = torch.zeros_like(chosen)
    random = torch.arange(1, EYE.choices + 1)[None].expand(len(chosen), -1)
    return {
        "chosen": chosen[:, None],
        "center": rest[:, None],
        "uniform": random,
        "permuted": chosen[permutation, None],
        "random_direction": torch.where((chosen > 0)[:, None], random, 0),
        "reversed": chosen[:, None],
    }


def steps(measured, price, permutation):
    """Columns enumerate equiprobable controls, coupled across the two scales."""
    out = {}
    for name, indices in alternatives(measured, price, permutation).items():
        source = measured.reversed_logits if name == "reversed" else measured.logits
        z = source.gather(1, indices)
        outcome = measured.contact[:, None].expand_as(z).double()
        ce = F.binary_cross_entropy_with_logits(z, outcome, reduction="none")
        move = (indices > 0).double()
        p = z.sigmoid()
        out[name] = {
            "action": indices,
            "probability": p,
            "contact": outcome,
            "movement": move,
            "loss": ce,
            "brier": (p - outcome).square(),
            "priced": ce + move * price,
        }
    return out


def score(samples, price, permutation, *, identical):
    """One row per condition. One scale in ordinary worlds, two in paired worlds."""
    results = [steps(s, price, permutation) for s in samples]
    merged = {}
    if len(samples) == 2:
        small, large = samples
        if not small.contact.all() or large.contact.any():
            raise ValueError("Invalid physical outcome in a matched pair")
        if identical and (
            not torch.equal(small.center, large.center)
            or not torch.equal(small.gains, large.gains)
        ):
            raise ValueError("The two views or pre-movement values differ")
    for name, first in results[0].items():
        metrics = {
            key: sum(v[name][key].mean().item() for v in results) / len(results)
            for key in first
            if key != "action"
        }
        if len(samples) == 2:
            second = results[1][name]
            if identical and not torch.equal(first["action"], second["action"]):
                raise ValueError("The two decisions differ on identical images")
            change = first["probability"] - second["probability"]
            metrics.update(
                gap=change.mean().item(),
                rank=change.gt(0).double().mean().item(),
                tied=change.eq(0).double().mean().item(),
            )
            if price == MAIN:
                row = torch.arange(len(change))[:, None]
                before = small.views[row, first["action"]]
                after = large.views[row, second["action"]]
                same = before.eq(after).flatten(-2).all(-1)
                metrics["distinct"] = (~same).double().mean().item()
                if identical and (same & change.ne(0)).any():
                    raise ValueError(
                        "Identical measured views gave different forecasts"
                    )
        merged[name] = metrics
    return merged


def scenes(name, i, cfg):
    if name == "ordinary":
        return (o.draw(CFG, cfg.block, cfg.ordinary_seed, i),)
    if name == "fixed":
        return tuple(o.ambiguous(CFG, cfg.block, cfg.fixed_seed, i).values())
    if name not in ("clear", "clutter"):
        raise ValueError("Unknown optical test")
    return ap.paired_range(CFG, cfg.block, cfg.pair_seed, i, clutter=name == "clutter")


def aggregate(rows, weights):
    if not rows or len(rows) != len(weights):
        raise ValueError("Provide weights for matching trials")
    return {
        name: {
            key: sum(w * p[name][key] for p, w in zip(rows, weights, strict=True))
            for key in row
            if all(key in p[name] for p in rows)
        }
        for name, row in rows[0].items()
    }


@torch.inference_mode()
def evaluate(model, chooser, assay):
    result = {str(price): {} for price in PRICES}
    for name, total in (
        ("ordinary", assay.ordinary),
        ("clear", assay.pairs),
        ("clutter", assay.pairs),
        ("fixed", assay.fixed),
    ):
        count = total // assay.block
        records = {price: [] for price in PRICES}
        for i in range(count):
            pair = [measure(model, chooser, world) for world in scenes(name, i, assay)]
            rng = RandomStream(assay.permutation_seed, "cpu", name, str(i))
            order = torch.randperm(assay.block, generator=rng.generator)
            for price in PRICES:
                records[price].append(
                    score(pair, price, order, identical=name in ("clear", "fixed"))
                )
        for price, values in records.items():
            result[str(price)][name] = aggregate(values, [1 / count] * count)
    for row in result.values():
        row["mixture"] = aggregate([row[k] for k in MIX], list(MIX.values()))
    return result


def settings(root, mode, seed, assay, schedule):
    path = root / f"{mode}-{seed}.json.gz"
    return dict(
        **fit.settings(mode, seed, schedule),
        assay=asdict(assay),
        prices=list(PRICES),
        weights=MIX,
        training=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def differences(row):
    v = {}
    for price, by_case in row.items():
        for key, data in by_case.items():
            chosen = data["chosen"]
            for k in ("center", "uniform", "permuted", "random_direction", "reversed"):
                if price == str(MAIN) or (
                    key == "mixture" and k in ("center", "uniform")
                ):
                    v[f"{price}.{key}.{k}"] = data[k]["priced"] - chosen["priced"]
            if "rank" in chosen and price == str(MAIN):
                for k in ("uniform", "random_direction", "permuted"):
                    v[f"rank.{key}.{k}"] = chosen["rank"] - data[k]["rank"]
    return v


def summarize(rows, seeds):
    means = {}
    scores = {}
    for mode in fit.MODES:
        records = [row[mode] for row in rows]
        means[mode] = {}
        for price in map(str, PRICES):
            means[mode][price] = {
                k: aggregate(
                    [row[price][k] for row in records],
                    [1 / len(records)] * len(records),
                )
                for k in records[0][price]
            }
        paired = [differences(row) for row in records]
        scores.update(
            {f"{mode}.{key}": [[v[key]] for v in paired] for key in paired[0]}
        )
    for case in ("mixture", "ordinary", "clear", "clutter", "fixed"):

        def chosen(i, mode, case=case):
            return rows[i][mode][str(MAIN)][case]["chosen"]["priced"]

        scores["training." + case] = [
            [chosen(i, "ordinary") - chosen(i, "enriched")] for i in range(len(rows))
        ]
    estimates = paired_curves(scores, seed=BOOT, repeats=32768)
    return {
        "seeds": list(seeds),
        "means": means,
        "paired": estimates,
        "fits": [{mode: differences(r[mode]) for mode in fit.MODES} for r in rows],
    }


def study(
    root,
    out,
    *,
    seeds=fit.SEEDS,
    modes=fit.MODES,
    assay=Assay(),
    schedule=TRAINING,
    resume=False,
    audit=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not modes
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Specify distinct seeds and training distributions")
    rows = []
    for seed in seeds:
        pair = {}
        for mode in modes:
            start = monotonic()
            dest = out / f"{mode}-{seed}.json.gz"
            metadata = settings(root, mode, seed, assay, schedule)
            if resume and not audit and dest.exists():
                data = load(dest)
                if data["settings"] != metadata:
                    raise ValueError(
                        "The evaluation refers to another trained eye or another assay"
                    )
            else:
                _, model, chooser = fit.read(root, mode, seed, schedule=schedule)
                data = {"settings": metadata, "scores": evaluate(model, chooser, assay)}
                if audit:
                    if load(dest) != data:
                        raise ValueError("Recomputed eye decisions differ")
                else:
                    save(dest, data)
            pair[mode] = data["scores"]
            obs = pair[mode][str(MAIN)]
            print(
                seed,
                mode,
                "mixture",
                *[
                    round(obs["mixture"][k]["priced"], 5)
                    for k in ("chosen", "center", "uniform", "permuted")
                ],
                "rank",
                *[round(obs["clear"][k]["rank"], 5) for k in ("chosen", "uniform")],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
        rows.append(pair)
    if tuple(modes) != fit.MODES:
        return None
    summary = summarize(rows, seeds)
    if tuple(seeds) == fit.SEEDS:
        path = out / "summary.json"
        if audit:
            if load(path) != summary:
                raise ValueError("The summary differs from the measurements")
        else:
            save(path, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/aperture"))
    p.add_argument("--out", type=Path, default=Path("runs/aperture-eval"))
    p.add_argument("--seeds", type=int, nargs="+", default=fit.SEEDS)
    p.add_argument("--modes", nargs="+", choices=fit.MODES, default=fit.MODES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
