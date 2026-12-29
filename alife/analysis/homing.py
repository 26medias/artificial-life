"""Test command scorers trained with and without access to repeated supply."""

from __future__ import annotations

import torch

from alife.analysis import odometry as o
from alife.analysis import sustenance as s
from alife.analysis import tiles
from alife.analysis import wayfinding as w
from alife.analysis.exploration import DESIGN
from alife.analysis.measurements import decode, encode
from alife.habitats import tiles as h
from alife.learning.branches import PairedSegment, stack_worlds
from alife.learning.odometry import NOISE
from alife.neural.odometry import MotionController

TRAINING = ("fixed", "repeated")
SUPPLY = ("nearest", "repeated")


@torch.inference_mode()
def paired_lives(actor, mixture, terrain, seed, layout, design, device, capture):
    """Share the same noise and starting state across actors and supplies."""
    n = design.worlds
    dim = len(terrain.shape)
    engine = h.build(terrain, mixture, actor, motion_noise=NOISE).to(device)
    first = engine.start(n, seed=seed)
    for key, x in w.geometry(first).items():
        if layout.setdefault(key, x) != x:
            raise ValueError("Unmatched starting geometry or wiring")
    branches = [h.restrict(first, key) for key in SUPPLY]
    simulation = PairedSegment(
        engine, o.measure, worlds=n, block=design.block, capture=capture
    )
    _, trace = simulation(stack_worlds(branches), design.end)
    row = {}
    for key, state, data in zip(SUPPLY, branches, trace.cpu().split(n, 1), strict=True):
        error = w.pack_disturbance(w.quantum(data[..., 6 + dim :]))
        if layout.setdefault("disturbance", error) != error:
            raise ValueError("Movement disturbances changed between conditions")
        row[key] = {
            "motor": encode(data[..., 0].T),
            "effects": s.digest(data[..., 1:6]),
            "positions": w.position_digest(w.quantum(data[..., 6 : 6 + dim])),
            "keep": state.fields["keep"].tolist(),
        }
    return row


@torch.inference_mode()
def sample(
    model, mixture, networks, terrain, seed, *, design=DESIGN, device="cpu", capture=0
):
    """Draw one set of disturbances by time across all sixteen histories."""
    if set(networks) != set(TRAINING):
        raise ValueError("Expected both training environments")
    dim = len(terrain.shape)
    layout = {}
    records = {}
    for method, network in networks.items():
        records[method] = {}
        for arm in tiles.ARMS:
            actor = MotionController(
                model, network, terrain.actions, dim, condition=arm
            )
            records[method][arm] = paired_lives(
                actor, mixture, terrain, seed, layout, design, device, capture
            )
    return {"layout": layout, "records": records}


def measures(meals, stores, design):
    """Include every individual, even one that never finds either nutrient."""
    effects = torch.cat((meals.sum(-1, keepdim=True), meals, stores), -1)
    rates = s.metrics(effects, design, None)
    rates["found"] = s.acquisition(meals, design.period, exclusive=False)["both"]
    late = meals[design.end // 2 :]
    rates["late_both"] = late.any(0).all(-1).double().mean().view(1)
    return rates


def inspect(data, terrain, design=DESIGN):
    layout = w.board(data["layout"], terrain, design)
    records = data["records"]
    if set(records) != set(TRAINING):
        raise ValueError("Missing paired training method")
    shape = torch.Size([design.worlds, design.end])
    uniform = None
    rates = {}
    for method, arms in records.items():
        if set(arms) != set(tiles.ARMS):
            raise ValueError("Missing direction control")
        histories = {k: {} for k in SUPPLY}
        for arm, environments in arms.items():
            if set(environments) != set(SUPPLY):
                raise ValueError("Missing supply condition")
            for supply, raw in environments.items():
                motor = decode(raw["motor"], shape).T
                motor, meals, stores, *_ = tiles.reconstruct(
                    motor, raw, supply, layout, terrain
                )
                histories[supply][arm] = (motor, meals)
                rates[method, supply, arm] = measures(meals, stores, design)
                if arm == "uniform":
                    if uniform is not None and not torch.equal(motor, uniform):
                        raise ValueError("Uniform commands changed across treatments")
                    uniform = motor
            tiles.compare(*histories["repeated"][arm], *histories["nearest"][arm])
        for row in histories.values():
            o.check_prefix({k: v[0] for k, v in row.items()}, row["intact"][1])
    out = {}
    for (method, supply, arm), stats in rates.items():
        for name, val in stats.items():
            out[f"{method}.{supply}.{arm}.{name}"] = val
            if method == "fixed":
                out[f"fixed-repeated.{supply}.{arm}.{name}"] = (
                    val - rates["repeated", supply, arm][name]
                )
            if arm != "intact":
                out[f"{method}.{supply}.intact-{arm}.{name}"] = (
                    rates[method, supply, "intact"][name] - val
                )
    return out
