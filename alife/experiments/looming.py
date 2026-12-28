"""Learn to predict contact from panoramic sequences and subsequent skin measurements."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from alife.experiments.archive import load, save
from alife.habitats.optics import Window, draw, sense
from alife.neural.looming import Outlook, TemporalRing

CAMERA = Window()
MODES = ("history", "snapshot")
SEEDS = (159011, 159017, 159029, 159037, 159049, 159061, 159071, 159079)
METRICS = ("joint", "binary", "skin", "reconstruction")


@dataclass(frozen=True)
class Fit:
    batches: int = 2000
    worlds: int = 128
    rate: float = 0.003
    reconstruct: float = 0.5
    texture: float = 1.0
    clip: float = 2.0
    intensity: bool = True

    def __post_init__(self):
        if (
            min(self.worlds, self.batches) < 1
            or not 0 < self.rate < 1
            or not 0 < self.clip < math.inf
            or not 0 <= self.texture < math.inf
            or not 0 <= self.reconstruct < math.inf
        ):
            raise ValueError("Invalid optical training schedule")


def create(seed, config=CAMERA, *, intensity=True):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return TemporalRing(
            Outlook(
                channels=config.channels,
                frames=config.frames,
                horizon=config.horizon,
                intensity=intensity,
            )
        )


def expose(images, mode):
    if mode == "history":
        return images
    if mode == "snapshot":
        return images[..., -1:, :, :].expand_as(images)
    raise ValueError("Unknown visual history")


def objective(model, batch, mode, fit):
    x = expose(batch.images, mode)
    logits, signature, reconstruction = model(x)
    likelihood = F.cross_entropy(logits, batch.port)
    feedback = (signature - batch.skin).square().sum(-1)
    hit = batch.port > 0
    error = (feedback * hit).sum() / hit.sum().clamp_min(1)
    restore = (reconstruction - x).square().mean()
    loss = likelihood + fit.texture * error + fit.reconstruct * restore
    odds = logits[:, 1:].logsumexp(-1)
    binary = F.binary_cross_entropy_with_logits(odds, hit.float())
    return loss, torch.stack(
        [likelihood.detach(), binary.detach(), error.detach(), restore.detach()]
    )


def settings(mode, seed, fit, config, model):
    if mode not in MODES:
        raise ValueError("Unknown input history")
    return {
        "seed": seed,
        "mode": mode,
        "camera": asdict(config),
        "network": asdict(model.spec),
        "fit": asdict(fit),
        "metrics": list(METRICS),
    }


def train(mode, seed, fit, config=CAMERA):
    model = create(seed, config, intensity=fit.intensity)
    optimizer = torch.optim.Adam(model.parameters(), lr=fit.rate)
    curve = []
    for i in range(fit.batches):
        if i in (1250, 1750):
            for group in optimizer.param_groups:
                group["lr"] *= 0.3
        batch = sense(config, draw(config, fit.worlds, seed, i))
        loss, stats = objective(model, batch, mode, fit)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), fit.clip, error_if_nonfinite=True
        )
        optimizer.step()
        curve.append(stats.tolist())
    return {
        **settings(mode, seed, fit, config, model),
        "curve": curve,
        "weights": {k: v.tolist() for k, v in model.state_dict().items()},
    }


def validate(data, mode, seed, *, fit=Fit(), config=CAMERA):
    model = create(seed, config, intensity=fit.intensity)
    expected = settings(mode, seed, fit, config, model)
    curve = torch.tensor(data["curve"])
    weights = {k: torch.tensor(v) for k, v in data["weights"].items()}
    if (
        any(data.get(k) != v for k, v in expected.items())
        or curve.shape != (fit.batches, len(METRICS))
        or not curve.isfinite().all()
        or curve.min() < 0
        or not all(v.isfinite().all() for v in weights.values())
    ):
        raise ValueError("Different optical setting or corrupt forecast training")
    model.load_state_dict(weights, strict=True)
    return model.eval()


def read(root, mode, seed, *, fit=Fit(), config=CAMERA):
    return validate(
        load(root / f"{mode}-{seed}.json.gz"), mode, seed, fit=fit, config=config
    )


def study(
    out,
    *,
    modes=MODES,
    seeds=SEEDS,
    fit=Fit(),
    config=CAMERA,
    audit=False,
    resume=False,
):
    for seed in seeds:
        for mode in modes:
            clock = monotonic()
            path = out / f"{mode}-{seed}.json.gz"
            existing = audit or (resume and path.exists())
            data = load(path) if existing else train(mode, seed, fit, config)
            validate(data, mode, seed, fit=fit, config=config)
            if not existing:
                save(path, data)
            metrics = torch.tensor(data["curve"][-50:]).mean(0).tolist()
            print(
                seed,
                mode,
                *(round(v, 4) for v in metrics),
                "seconds",
                round(monotonic() - clock, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/looming"))
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
