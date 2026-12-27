"""Separate reconstruction quality from behavioral transfer of an ambient sense."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from alife.core import Controller, Decision, Engine, Organism, SensorArray
from alife.habitats import Budget, Landscape, Thruster
from alife.retina import CHANNELS, Retina, pretrained, samples
from alife.spatial import Box, Grid, circle
from alife.spatial.sensors import Internal


class Projection(nn.Module):
    def __init__(self, x: torch.Tensor, k: int):
        super().__init__()
        center = x.mean(0)
        if k:
            _, vectors = torch.linalg.eigh(torch.cov(x.T))
            axes = vectors[:, -k:]
            matrix = axes @ axes.T
        else:
            matrix = x.new_zeros(len(center), len(center))
        self.register_buffer("center", center)
        self.register_buffer("projection", matrix)

    def forward(self, x):
        return (x - self.center) @ self.projection + self.center


class ConcentrationResponse(Controller):
    """Designed reference rule used unchanged with all representations."""

    def __init__(self, codec):
        super().__init__()
        self.codec = codec
        self.scent = CHANNELS.index("scent")

    def forward(self, observations, memory, genes, rng):
        perceived = self.codec(observations["eye.frame"])
        response = (9 * perceived[..., self.scent]).softmax(-1)
        opening = (1.2 - observations["body.energy"]).clamp(0, 1)
        return Decision({"ports": response, "open": opening})


FAMILIAR = (0.15, 0.85, 0.46, 0.3, 0.0)


def habitat(codec, n, material=FAMILIAR):
    grid = Grid(Box((3.0, 3.0), True), (16, 16))
    medium = Landscape(
        grid,
        {"test": n},
        Budget(reproduce=False, lifespan=500),
        regrowth=0.009,
        stock=0.10,
    )
    eye = Retina(grid, 1.35, illumination="illumination")
    sensor = SensorArray(eye=eye, body=Internal("energy"))
    motor = Thruster(circle(48), material=material, radius=0.075, work=0.002)
    engine = Engine(
        medium, {"test": Organism(n, sensor, ConcentrationResponse(codec), motor)}
    )
    return engine


def errs(model, x):
    y = model(x)
    e = (y - x).square().mean(0)

    def approach(v):
        return (v[:, CHANNELS.index("proximity")] > 0.5) & (
            v[:, CHANNELS.index("closing")] > 0.15
        )

    p, q = approach(x), approach(y)
    hit = x[:, 0] > 0
    hit_mse = (y[hit] - x[hit]).square().mean() if hit.any() else None
    return {
        "mse": e.mean().item(),
        "hit_mse": hit_mse.item() if hit_mse is not None else None,
        "hits": hit.sum().item(),
        "n": len(x),
        "approaching": p.sum().item(),
        "false_negatives": (p & ~q).sum().item(),
        "false_positives": (~p & q).sum().item(),
        "channels": dict(zip(CHANNELS, e.tolist(), strict=True)),
    }


def paired(x, raw):
    d = x - raw
    return {
        "mean_intake": x.mean().item(),
        "difference_from_raw": d.mean().item(),
        "paired_se": (d.std() / len(d) ** 0.5).item(),
        "worlds": x.tolist(),
    }


@torch.no_grad()
def rollout(
    n,
    light,
    worlds,
    steps,
    seed,
    device,
    *,
    codec=None,
    material=FAMILIAR,
    material_seed=None,
):
    record = codec is None
    engine = habitat(nn.Identity() if record else codec, n, material).to(device)
    state = engine.start(worlds, seed=seed)
    if material_seed is not None:
        g = torch.Generator(device=device).manual_seed(material_seed)
        body = state.groups["test"].body
        body["material"] = torch.rand(
            *body["material"].shape, generator=g, device=device
        )
    state.fields["illumination"] = torch.full((worlds,), light, device=device)
    total = torch.zeros(worlds, device=device)
    scenes = []
    for tick in range(steps):
        step = engine(state)
        rec = step.records["test"]
        total += rec.events["received"].sum(1)
        if record and tick % 16 == 0:
            scenes.append(rec.observations["eye.frame"][rec.uid >= 0].flatten(0, 1))
        state = step.state
    return total.cpu() / n, torch.cat(scenes, 0) if record else None


@torch.no_grad()
def run(data, worlds=64, steps=128, device="cpu"):
    if worlds < 2 or steps <= 0:
        raise ValueError("Need at least two worlds and one tick")
    train, test = samples(data)
    models = {
        "raw": nn.Identity(),
        "mean": Projection(train, 0),
        "pca8": Projection(train, 8),
        "neural8": pretrained(),
    }
    data = {"synthetic": {key: errs(model, test) for key, model in models.items()}}
    for desc, n, light in [
        ("sparse_bright", 5, 0.92),
        ("sparse_dim", 5, 0.5),
        ("crowded_bright", 24, 0.92),
        ("crowded_dim", 24, 0.5),
    ]:
        totals = {}
        for key, codec in models.items():
            totals[key], batch = rollout(
                n,
                light,
                worlds,
                steps,
                83501,
                device,
                codec=None if key == "raw" else codec,
            )
            if key == "raw":
                rays = batch
        data[desc] = {
            "individuals": n,
            "illumination": light,
            "rays": len(rays),
            "reconstruction": {key: errs(model, rays) for key, model in models.items()},
            "behavior": {key: paired(v, totals["raw"]) for key, v in totals.items()},
        }
    return {"worlds": worlds, "steps": steps, "device": device, "data": data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=64)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--out", type=Path, default=Path("runs/perception.json"))
    p.add_argument("--data", type=Path, default=Path("runs/rays.bin"))
    args = p.parse_args()
    torch.set_num_threads(2)
    out = run(args.data, args.worlds, args.steps, args.device)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    for condition, metrics in out["data"].items():
        for name, model in metrics.get("reconstruction", metrics).items():
            print(
                condition,
                name,
                "mse",
                round(model["mse"], 6),
                "scent",
                round(model["channels"]["scent"], 6),
                "intake",
                round(
                    metrics.get("behavior", {}).get(name, {}).get("mean_intake", 0), 5
                ),
            )
