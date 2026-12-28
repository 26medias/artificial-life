"""Train a movable eye and a policy for buying a single additional measurement."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from alife.core import RandomStream, select
from alife.experiments.archive import load, save
from alife.experiments.looming import CAMERA, Fit, objective
from alife.habitats import aperture as ap
from alife.habitats import optics as o
from alife.neural.looming import Outlook, TemporalRing
from alife.neural.viewpoint import ViewValue

SEEDS = (160011, 160017, 160029, 160037, 160049, 160061, 160071, 160079)
MODES = ("ordinary", "enriched")
EYE = ap.Aperture()
SPEC = Outlook(
    channels=CAMERA.channels + 3, frames=CAMERA.frames + 1, horizon=CAMERA.horizon
)


@dataclass(frozen=True)
class Schedule:
    vision: int = 3000
    decisions: int = 2000
    worlds: int = 128
    rate: float = 0.003
    clip: float = 2.0

    def __post_init__(self):
        if (
            min(self.vision, self.decisions, self.worlds) < 1
            or not 0 < self.rate < 1
            or not 0 < self.clip < math.inf
        ):
            raise ValueError("Specify a positive training schedule")


def make(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TemporalRing(SPEC, touch_channels=CAMERA.channels)
        chooser = ViewValue(SPEC.latent, SPEC.horizon)
        return model, chooser


def scene(mode, n, seed, index):
    if mode not in MODES:
        raise ValueError("Unknown distribution of visual experience")
    if mode == "ordinary" or index % 3:
        return o.draw(CAMERA, n, seed, index)
    small, large = ap.paired_range(CAMERA, n, seed, index, clutter=index % 6 == 0)
    coin = RandomStream(seed, "cpu", "scale", str(index)).uniform(n) < 0.5
    return replace(
        small,
        **{
            k: select(coin, getattr(small, k), getattr(large, k))
            for k in ("position", "velocity", "radius")
        },
    )


def expose(source, images, action):
    """Measure the selected location. Zero is the centered eye."""
    offset = EYE.positions(images)[action]
    light = ap.read(CAMERA, source, offset[:, None])[:, 0]
    return ap.stack(images, light, offset / EYE.radius)


def before(images):
    return ap.stack(
        images, images[..., -1, :, :], images.new_zeros(*images.shape[:-3], 2)
    )


def loss_per_clip(contact, port):
    """Binary log loss for any contact, given raw logits at each port and time."""
    odds = contact.flatten(-2).logsumexp(-1) - math.log(
        contact.shape[-2] * contact.shape[-1]
    )
    return F.binary_cross_entropy_with_logits(
        odds, port.gt(0).to(odds.dtype), reduction="none"
    )


def update(optimizer, model, loss, index, milestones, clip):
    if index in milestones:
        optimizer.param_groups[0]["lr"] *= 0.3
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()


def fit_eye(model, mode, seed, schedule):
    fit = Fit(
        batches=schedule.vision,
        worlds=schedule.worlds,
        rate=schedule.rate,
        clip=schedule.clip,
        intensity=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=fit.rate)
    curve = []
    for i in range(fit.batches):
        source = scene(mode, fit.worlds, seed, i)
        batch = o.sense(CAMERA, source)
        u = RandomStream(seed, "cpu", "actions", str(i)).uniform(fit.worlds)
        # With eight alternatives this leaves 4 of 12 equal bins at the center.
        choice = (u * (EYE.choices * 1.5)).long().sub(EYE.choices // 2 - 1).clamp_min(0)
        x = expose(source, batch.images, choice)
        loss, metrics = objective(model, replace(batch, images=x), "history", fit)
        update(optimizer, model, loss, i, (1850, 2650), fit.clip)
        curve.append(metrics.tolist())
    return curve


@torch.no_grad()
def experience(model, mode, seed, index, n):
    source = scene(mode, n, seed, index)
    batch = o.sense(CAMERA, source)
    # Explore one new location independently of its possible outcome.
    u = RandomStream(seed, "cpu", "exploration", str(index)).uniform(n)
    choice = 1 + (u * EYE.choices).long()
    candidate = EYE.positions(batch.images)[choice]
    posture = ap.joints(candidate / EYE.radius, CAMERA.rays)
    x = before(batch.images)
    extra = expose(source, batch.images, choice)
    z, moved = model.encode(torch.cat((x, extra), 0)).chunk(2)
    contact = model.contact(z)
    gain = loss_per_clip(contact, batch.port) - loss_per_clip(
        model.contact(moved), batch.port
    )
    return z, contact, posture, gain


def fit_policy(model, chooser, mode, seed, schedule):
    model.eval().requires_grad_(False)
    optimizer = torch.optim.Adam(chooser.parameters(), lr=schedule.rate)
    curve = []
    for j in range(schedule.decisions):
        z, contact, posture, gain = experience(
            model, mode, seed, schedule.vision + j, schedule.worlds
        )
        value = chooser(z, contact, posture)
        loss = F.mse_loss(value, gain)
        update(optimizer, chooser, loss, j, (1300, 1800), schedule.clip)
        curve.append([loss.item(), gain.mean().item(), value.detach().mean().item()])
    return curve


def settings(mode, seed, schedule):
    if mode not in MODES:
        raise ValueError("Unknown training distribution")
    return {
        "seed": seed,
        "distribution": mode,
        "schedule": asdict(schedule),
        "camera": asdict(CAMERA),
        "aperture": asdict(EYE),
        "network": asdict(SPEC),
        "eye_metrics": ["joint", "binary", "skin", "reconstruction"],
        "policy_metrics": ["squared_error", "realized_gain", "estimated_gain"],
    }


def weights(model):
    return {k: v.tolist() for k, v in model.state_dict().items()}


def restore(model, source):
    values = {k: torch.tensor(v) for k, v in source.items()}
    if not all(v.isfinite().all() for v in values.values()):
        raise ValueError("Nonfinite network weights")
    model.load_state_dict(values)
    return model.eval()


def read(root, mode, seed, *, schedule=Schedule(), stage="policy"):
    data = load(root / f"{mode}-{seed}.json.gz")
    if any(data.get(k) != v for k, v in settings(mode, seed, schedule).items()):
        raise ValueError("Different body, world or training schedule")
    if stage not in ("eye", "policy"):
        raise ValueError("Unknown phase")
    model, chooser = make(seed)
    for key, length, net in (
        ("eye", schedule.vision, model),
        ("policy", schedule.decisions, chooser),
    ):
        curve = torch.tensor(data[key]["curve"])
        if (
            curve.shape != (length, len(data[f"{key}_metrics"]))
            or not curve.isfinite().all()
            or curve[:, 0].min() < 0
        ):
            raise ValueError("Invalid learning history")
        restore(net, data[key]["weights"])
        if key == stage:
            break
    return data, model, chooser


def study(
    out, *, seeds=SEEDS, modes=MODES, schedule=Schedule(), resume=False, audit=False
):
    for seed in seeds:
        for mode in modes:
            start = monotonic()
            path = out / f"{mode}-{seed}.json.gz"
            if audit or (resume and path.exists()):
                data, model, chooser = read(
                    out,
                    mode,
                    seed,
                    schedule=schedule,
                    stage="policy" if audit or "policy" in load(path) else "eye",
                )
            else:
                model, chooser = make(seed)
                data = settings(mode, seed, schedule)
                data["eye"] = {
                    "curve": fit_eye(model, mode, seed, schedule),
                    "weights": weights(model),
                }
                save(path, data)
            print(
                seed,
                mode,
                "eye",
                *[
                    round(v, 5)
                    for v in torch.tensor(data["eye"]["curve"][-50:]).mean(0).tolist()
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )
            if "policy" not in data:
                data["policy"] = {
                    "curve": fit_policy(model, chooser, mode, seed, schedule),
                    "weights": weights(chooser),
                }
                save(path, data)
            read(out, mode, seed, schedule=schedule)
            print(
                seed,
                mode,
                "policy",
                *[
                    round(v, 5)
                    for v in torch.tensor(data["policy"]["curve"][-50:])
                    .mean(0)
                    .tolist()
                ],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/aperture"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(p.parse_args()))
