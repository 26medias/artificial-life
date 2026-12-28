"""Learn common memory keys from paired light and odor with no contact signals."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from alife.experiments.archive import load, save
from alife.habitats.optics import camera
from alife.habitats.trails import Trails, environment, scent, sense
from alife.neural.coincidence import Address, Concurrent, coincidence

SCENE = Trails()
MODES = ("together", "shuffled")
AVAILABLE = (*MODES, "independent")
SEEDS = (166011, 166017, 166029, 166037, 166049, 166061, 166071, 166079)
METRICS = ("match", "light", "odor")


@dataclass(frozen=True)
class Training:
    batches: int = 1600
    worlds: int = 128
    rate: float = 0.002
    reconstruction: float = 0.5
    temperature: float = 0.1
    clip: float = 2.0

    def __post_init__(self):
        if (
            self.worlds < 2
            or self.batches < 1
            or not 0 < self.rate < 1
            or not 0 <= self.reconstruction < math.inf
            or not 0 < self.temperature < math.inf
            or not 0 < self.clip < math.inf
        ):
            raise ValueError("Invalid matching schedule")


def create(seed, scene=SCENE):
    channels = {"light": scene.window.channels, "odor": scene.compounds}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Concurrent(channels, Address(frames=scene.window.frames))


def objective(model, readings, mode, fit):
    if mode not in AVAILABLE or set(readings) != set(model):
        raise ValueError("Expected two configured sensory arrays and a known pairing")
    keys = {}
    errors = []
    for k, stream in model.items():
        x = readings[k]
        local = stream.encode(x)
        keys[k] = stream.pool(local)[0]
        errors.append(
            F.mse_loss(stream.decode(local), x) / x.square().mean().clamp_min(1e-6)
        )
    other = keys["odor"].roll(1, 0) if mode == "shuffled" else keys["odor"]
    loss = coincidence(keys["light"], other, fit.temperature)
    return loss + fit.reconstruction * sum(errors), torch.stack(
        [loss, *errors]
    ).detach()


def settings(seed, mode, fit, scene, model):
    return {
        "seed": seed,
        "mode": mode,
        "schedule": asdict(fit),
        "scene": asdict(scene),
        "architecture": asdict(model.spec),
        "metrics": list(METRICS),
    }


def readings(scene, worlds, seed, tick, mode, device):
    state = environment(scene, worlds, seed, tick, device=device)
    if mode == "independent":
        # Even the alternatives in the matching loss come from unrelated scenes.
        other = environment(scene, worlds, seed, f"other.{tick}", device=device)
        return {"light": camera(scene.window, state), "odor": scent(scene, other)}
    return sense(scene, state)


def train(seed, mode, *, fit=Training(), scene=SCENE, device="cpu"):
    model = create(seed, scene).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=fit.rate)
    curve = []
    for tick in range(fit.batches):
        x = readings(scene, fit.worlds, seed, tick, mode, device)
        loss, metrics = objective(model, x, mode, fit)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), fit.clip)
        optimizer.step()
        curve.append(metrics)
    return {
        **settings(seed, mode, fit, scene, model),
        "curve": torch.stack(curve).tolist(),
        "device": str(device),
        "torch": str(torch.__version__),
        "weights": {k: v.tolist() for k, v in model.state_dict().items()},
    }


def validate(data, seed, mode, *, fit=Training(), scene=SCENE):
    model = create(seed, scene)
    expected = settings(seed, mode, fit, scene, model)
    curve = torch.tensor(data["curve"])
    weights = {k: torch.tensor(v) for k, v in data["weights"].items()}
    if (
        mode not in AVAILABLE
        or any(data.get(k) != v for k, v in expected.items())
        or curve.shape != (fit.batches, len(METRICS))
        or not curve.isfinite().all()
        or curve.min() < 0
        or not all(v.isfinite().all() for v in weights.values())
    ):
        raise ValueError("Pairing configuration changed or training archive invalid")
    model.load_state_dict(weights, strict=True)
    return model.eval()


def read(root, seed, mode, **kwargs):
    return validate(load(root / f"{mode}-{seed}.json.gz"), seed, mode, **kwargs)


def study(
    out,
    *,
    seeds=SEEDS,
    modes=MODES,
    fit=Training(),
    scene=SCENE,
    device="cpu",
    resume=False,
    audit=False,
):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not modes
        or len(set(modes)) != len(modes)
        or set(modes) - set(AVAILABLE)
    ):
        raise ValueError("Use distinct valid modes and seeds")
    for seed in seeds:
        for mode in modes:
            start = monotonic()
            path = out / f"{mode}-{seed}.json.gz"
            existing = audit or (resume and path.exists())
            data = (
                load(path)
                if existing
                else train(seed, mode, fit=fit, scene=scene, device=device)
            )
            validate(data, seed, mode, fit=fit, scene=scene)
            if not existing:
                save(path, data)
            result = torch.tensor(data["curve"][-50:]).mean(0).tolist()
            print(
                seed,
                mode,
                *[round(v, 5) for v in result],
                "seconds",
                round(monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/coincidence"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--modes", nargs="+", default=MODES, choices=AVAILABLE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(2)
    study(**vars(parser.parse_args()))
