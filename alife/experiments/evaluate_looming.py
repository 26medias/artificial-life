"""Compare image sequences and snapshots on future touch and matched approaches."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from alife.analysis.estimates import paired_curves
from alife.experiments import looming as l
from alife.experiments.archive import load, save
from alife.habitats.optics import ambiguous, draw, matching, sense

BOOT = 159151
TRAINING = l.Fit()
CONTROLS = ("last", "backwards")
CASES = ("ordinary", "more_rays", "larger_body")


@dataclass(frozen=True)
class Assay:
    worlds: int = 8192
    block: int = 256
    pairs: int = 4096
    scale: int = 1024
    scene_seed: int = 159101
    match_seed: int = 159113
    ambiguous_seed: int = 159127

    def __post_init__(self):
        if (
            min(self.worlds, self.block, self.pairs, self.scale) < 1
            or self.worlds % self.block
        ):
            raise ValueError("Use whole batches and positive test counts")


def exposures(images, arm):
    if arm == "last":
        return l.expose(images, "snapshot")
    if arm == "backwards":
        return torch.cat((images[..., :-1, :, :].flip(-3), images[..., -1:, :, :]), -3)
    return l.expose(images, arm)


def predict(model, images, arm):
    latent = model.encode(exposures(images, arm))
    logits, texture = model.forecast(latent)
    return logits.double(), texture.double()


def estimate(batch, logits, texture):
    actual = batch.port
    target = actual > 0
    rays = batch.images.shape[-2]
    score = logits[:, 1:].logsumexp(-1)
    logloss = F.binary_cross_entropy_with_logits(
        score, target.double(), reduction="none"
    )
    p = score.sigmoid()
    conditional = logits[:, 1:].softmax(-1).unflatten(-1, (-1, rays))
    clock = torch.arange(1, conditional.shape[1] + 1, dtype=conditional.dtype)
    when = (conditional.sum(-1) * clock).sum(-1)
    where = conditional.sum(1).argmax(-1)
    gap = (where - (actual - 1)).remainder(rays)
    angle = torch.minimum(gap, rays - gap).double() * (360 / rays)
    time = ((actual - 1) // rays + 1 - when).abs()
    sq = (texture - batch.skin.double()).square().sum(-1)
    return {
        "probability": p,
        "hit": target.double(),
        "binary": logloss,
        "joint": F.cross_entropy(logits, actual, reduction="none"),
        "brier": (p - target.double()).square(),
        "angle": angle,
        "time": time,
        "skin": sq,
    }


def collapse(rows):
    v = {k: torch.cat([s[k] for s in rows]) for k in rows[0]}
    p, y = v["probability"], v["hit"]
    hit = y.bool()
    if not hit.any() or hit.all():
        raise ValueError("Need both contacts and misses for these comparisons")
    means = {
        k: (x[hit] if k in ("angle", "time", "skin") else x).mean().item()
        for k, x in v.items()
    }
    means.update(when_hit=p[hit].mean().item(), when_miss=p[~hit].mean().item())
    index = (10 * p).long().clamp(0, 9)
    calibration = {
        "n": torch.bincount(index, minlength=10).tolist(),
        "hits": torch.bincount(index[hit], minlength=10).tolist(),
        "predicted_sum": torch.bincount(index, weights=p, minlength=10).tolist(),
    }
    return {"means": means, "calibration": calibration}


def config(case):
    if case == "ordinary":
        return l.CAMERA
    if case == "more_rays":
        return replace(l.CAMERA, rays=96)
    if case == "larger_body":
        return replace(l.CAMERA, radius=0.125)
    raise ValueError("Unknown test geometry")


@torch.inference_mode()
def clips(models, case, assay):
    settings = config(case)
    arms = {**models}
    if case == "ordinary":
        arms.update(dict.fromkeys(CONTROLS, models["history"]))
    readings = {k: [] for k in arms}
    for index in range(assay.worlds // assay.block):
        obs = sense(settings, draw(settings, assay.block, assay.scene_seed, index))
        for k, model in arms.items():
            readings[k].append(estimate(obs, *predict(model, obs.images, k)))
    return {k: collapse(v) for k, v in readings.items()}


def check(data, *, scale):
    ref = next(iter(data.values())).images
    for name, sample in data.items():
        if not (sample.port > 0).eq(name in ("approach", "small")).all():
            raise ValueError("The physical outcomes of matched scenes are incorrect")
        if not torch.equal(ref[:, -1], sample.images[:, -1]):
            raise ValueError("The present measurements must be identical")
        if scale and not torch.equal(ref, sample.images):
            raise ValueError("Optically indistinguishable movements differ")


@torch.inference_mode()
def paired(models, scenes, block, *, scale=False):
    data = {k: sense(l.CAMERA, v) for k, v in scenes.items()}
    check(data, scale=scale)
    report = {}
    for name, model in models.items():
        values = {}
        for k, sample in data.items():
            values[k] = torch.cat(
                [
                    predict(model, clip, name)[0][:, 1:].logsumexp(-1).sigmoid()
                    for clip in sample.images.split(block)
                ]
            )
        if scale or name == "snapshot":
            reference = next(iter(values.values()))
            if not all(torch.equal(reference, x) for x in values.values()):
                raise ValueError("Different forecasts despite identical inputs")
        means = {k: v.mean().item() for k, v in values.items()}
        if not scale:
            for k in ("retreat", "miss"):
                delta = values["approach"] - values[k]
                means["over_" + k] = delta.mean().item()
                means["above_" + k] = (delta > 0).double().mean().item()
        report[name] = means
    return report


def settings(root, seed, assay, fit):
    return {
        "seed": seed,
        "assay": asdict(assay),
        "fit": asdict(fit),
        "worlds": {k: asdict(config(k)) for k in CASES},
        "sources": {
            k: hashlib.sha256((root / f"{k}-{seed}.json.gz").read_bytes()).hexdigest()
            for k in l.MODES
        },
    }


def record(root, seed, assay, fit):
    models = {k: l.read(root, k, seed, fit=fit) for k in l.MODES}
    return {
        **settings(root, seed, assay, fit),
        "streams": {k: clips(models, k, assay) for k in CASES},
        "probes": {
            "clutter": paired(
                models, matching(l.CAMERA, assay.pairs, assay.match_seed), assay.block
            ),
            "alone": paired(
                models,
                matching(l.CAMERA, assay.pairs, assay.match_seed, background=False),
                assay.block,
            ),
            "scale": paired(
                models,
                ambiguous(l.CAMERA, assay.scale, assay.ambiguous_seed),
                assay.block,
                scale=True,
            ),
        },
    }


def flatten(data):
    row = {}
    for case, entries in data["streams"].items():
        for arm, sample in entries.items():
            for k, v in sample["means"].items():
                row[f"{case}.{arm}.{k}"] = v
                if arm != "history":
                    row[f"{case}.{arm}-history.{k}"] = (
                        v - entries["history"]["means"][k]
                    )
    for case, entries in data["probes"].items():
        for arm, values in entries.items():
            row.update({f"{case}.{arm}.{k}": v for k, v in values.items()})
    return row


def summarize(records):
    rows = [flatten(d) for d in records]
    values = {k: [[row[k]] for row in rows] for k in rows[0]}
    result = paired_curves(values, seed=BOOT, repeats=32768)
    return {
        "seeds": [d["seed"] for d in records],
        "assay": records[0]["assay"],
        "fits": rows,
        "statistics": {
            k: {name: x[0] for name, x in group.items()}
            for k, group in result["estimates"].items()
        },
        "bootstrap_seed": BOOT,
        "repeats": 32768,
    }


def study(
    root, out, *, seeds=l.SEEDS, assay=Assay(), fit=TRAINING, resume=False, audit=False
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify unique pairs of fitted models")
    records = []
    for seed in seeds:
        clock = monotonic()
        path = out / f"{seed}.json.gz"
        if resume and not audit and path.exists():
            item = load(path)
            if any(item[k] != v for k, v in settings(root, seed, assay, fit).items()):
                raise ValueError("Mismatched cameras or models")
        else:
            item = record(root, seed, assay, fit)
            if audit:
                if load(path) != item:
                    raise ValueError("Recomputed forecasts disagree")
            else:
                save(path, item)
        records.append(item)
        row = flatten(item)
        print(
            seed,
            "loss",
            *(round(row[f"ordinary.{k}.binary"], 4) for k in l.MODES),
            "matched",
            *(
                round(row[f"clutter.history.{k}"], 4)
                for k in ("approach", "retreat", "miss")
            ),
            "seconds",
            round(monotonic() - clock, 1),
            flush=True,
        )
    report = summarize(records)
    if tuple(seeds) == l.SEEDS:
        path = out / "summary.json"
        if audit:
            if load(path) != report:
                raise ValueError("Summary differs from forecasts")
        else:
            save(path, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/looming"))
    p.add_argument("--out", type=Path, default=Path("runs/looming-eval"))
    p.add_argument("--seeds", type=int, nargs="+", default=l.SEEDS)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
