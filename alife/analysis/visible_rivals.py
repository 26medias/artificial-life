"""Paired optical and depletion interventions with a movement-only audit."""

from __future__ import annotations

from copy import copy
from dataclasses import replace

import torch

from alife.analysis.risk import decode, encode
from alife.habitats import visible_rivals as h
from alife.spatial import circle, entry_time

SIZE = 8
ARMS = tuple(
    f"{supply}.{appearance}.{access}"
    for supply in h.FIELDS
    for appearance in h.APPEARANCE
    for access in (("intact",) if appearance == "dark" else ("intact", "blocked"))
)
COLUMNS = ("command", "alive", "meals", "injuries", "energy", "integrity", "missed")


def conditions(scene):
    return replace(h.SCENE, rays=scene.rays, channels=scene.channels)


def setting(model, scene, law, arm):
    if arm not in ARMS:
        raise ValueError("Unknown shared-field intervention")
    supply, appearance, access = arm.split(".")
    actor = copy(model)
    actor.intervention = "intact" if access == "intact" else "no_recall"
    return h.build(
        actor,
        cfg=conditions(scene),
        law=law,
        founders=SIZE,
        supply=supply,
        appearance=appearance,
    )


def initial(state):
    body = state.groups[h.GROUP].body
    f = state.fields
    return {
        "position": body["position"].tolist(),
        "reserves": encode(body["reserves"].cpu()),
        "centers": f["surfaces.position"].tolist(),
        "velocity": f["surfaces.velocity"].tolist(),
        "active": encode(f["surfaces.active"].cpu()),
        "positive": encode(f["positive"].cpu()),
    }


@torch.inference_mode()
def follow(sim, state, steps):
    records, contacts = [], []
    for _ in range(steps):
        step = sim(state)
        row = step.records[h.GROUP]
        event = row.events
        state = step.state
        alive = state.groups[h.GROUP].alive
        records.append(
            torch.stack(
                (
                    row.actions["motor"],
                    alive,
                    event["meals"],
                    event["injuries"],
                    *event["after"].unbind(-1),
                    event["missed"],
                ),
                -1,
            )
        )
        contacts.append(event["contact"])
    final = state.fields["available"]
    return {
        "trace": encode(torch.stack(records).cpu()),
        "hits": torch.stack(contacts).flatten().nonzero().flatten().tolist(),
        "remaining": encode(final.cpu()),
    }


@torch.inference_mode()
def sample(model, scene, law, layout, seed, index):
    records = {}
    for arm in ARMS:
        sim = setting(model, scene, law, arm).to(layout.device)
        if not records:
            start = sim.start(layout.worlds, seed=seed + index * 100000)
            setting_data = initial(start)
        records[arm] = follow(sim, start, scene.steps)
    return {"initial": setting_data, "records": records}


def binary(data, shape):
    values = decode(data, torch.Size(shape))
    if (values > 1).any():
        raise ValueError("Expected a binary surface mask")
    return values.bool()


def geometry(raw, cfg, law, worlds):
    """Recover the realized world independently of the generator on its device."""
    position, centers, drift = (
        torch.tensor(raw[k], dtype=torch.float32)
        for k in ("position", "centers", "velocity")
    )
    surface = (worlds, cfg.surfaces)
    active = binary(raw["active"], surface)
    positive = binary(raw["positive"], surface)
    reserves = decode(raw["reserves"], torch.Size((worlds, SIZE, 2)))
    speed = drift.norm(dim=-1)
    low = torch.tensor([law.minimum_energy, 1])
    high = torch.tensor([law.stores.capacity, law.stores.strength])
    if (
        position.shape != (worlds, SIZE, 2)
        or centers.shape != (*surface, 2)
        or centers.shape != drift.shape
        or not all(x.isfinite().all() for x in (position, centers, drift))
        or any(((x < 0) | (x >= cfg.side)).any() for x in (position, centers))
        or ((speed < cfg.slow - 1e-6) | (speed > cfg.fast + 1e-6)).any()
        or ((reserves < low) | (reserves > high)).any()
    ):
        raise ValueError("Invalid initial field or stores")
    delta = cfg.box.displacement(centers[:, None] - position[:, :, None])
    excluded = (
        delta.square().sum(-1) <= (centers.new_tensor(cfg.radius) + cfg.disc).square()
    )
    if (active != ~excluded.any(1)).any():
        raise ValueError("Initial placement disagrees with availability")
    return position, centers, drift, active, positive, reserves


def unpack(data, start, law, steps):
    """Check every store and death, counting the fatal decision exactly once."""
    n, b = start.shape[:2]
    table = decode(data, torch.Size((steps, n, b, len(COLUMNS))))
    command, alive, meals, injuries, energy, tissue, missed = table.unbind(-1)
    before = torch.cat((torch.ones_like(alive[:1]), alive[:-1])).bool()
    prior = torch.cat((start.unsqueeze(0), table[:-1, ..., 4:6]))
    fuel = (prior[..., 0] + law.food * meals - law.stores.maintenance).clamp(
        0, law.stores.capacity
    )
    integrity = (prior[..., 1] + law.stores.repair - law.damage * injuries).clamp(
        0, law.stores.strength
    )
    if (
        table[~before].any()
        or (command > 8).any()
        or (injuries > meals).any()
        or (energy != fuel * before).any()
        or (tissue != integrity * before).any()
        or (alive != (before & (energy > 0) & (tissue > 0))).any()
    ):
        raise ValueError("Activity, motor or physical balance disagrees")
    empty = before & (energy == 0)
    hurt = before & (tissue == 0)
    totals = {
        "decisions": before.sum(0),
        "survived": alive[-1],
        "starved": (empty & ~hurt).sum(0),
        "injured": (hurt & ~empty).sum(0),
        "both": (hurt & empty).sum(0),
        "meals": meals.sum(0),
        "injuries": injuries.sum(0),
        "missed": missed.sum(0),
        "moves": command.ne(0).sum(0),
    }
    return {k: v.sum().item() / b for k, v in totals.items()}, (
        command,
        before,
        meals,
        injuries,
        missed,
    )


def verify_contacts(cfg, layout, events, recorded, supply):
    """Rebuild the paths and earliest contacts using no observations or brain."""
    position, centers, drift, live, positive, _ = layout
    command, before, meals, injuries, missed = events
    shape = (*command.shape, cfg.surfaces)
    ids = torch.tensor(recorded["hits"])
    hits = torch.zeros(shape, dtype=torch.bool)
    if ids.numel():
        if (
            ids.ndim != 1
            or ids.dtype != torch.long
            or (ids.diff() <= 0).any()
            or ids[0] < 0
            or ids[-1] >= hits.numel()
        ):
            raise ValueError("Invalid contact indices")
        hits.view(-1)[ids] = True
    if not hits.sum(-1).equal(meals) or not (hits & ~positive[:, None]).sum(-1).equal(
        injuries
    ):
        raise ValueError("Resource identity or contact count changed")
    available = live[:, None].expand(-1, SIZE, -1)
    radius = position.new_tensor(cfg.radius) + cfg.disc
    thrust = torch.cat((torch.zeros(1, 2), circle(8)))[command] * cfg.thrust
    for tick, velocity in enumerate(thrust):
        time = entry_time(
            cfg.box,
            centers[:, None] - position[:, :, None],
            drift[:, None] - velocity[:, :, None],
            radius,
        )
        eligible = available & before[tick, :, :, None] & time.isfinite()
        used = hits[tick]
        if supply == "shared":
            earliest = time.masked_fill(~eligible, torch.inf).amin(1, keepdim=True)
            if (used.sum(1) != eligible.any(1)).any() or (
                used & (time != earliest)
            ).any():
                raise ValueError("A shared surface must go to one earliest arrival")
            spent = used.any(1, keepdim=True)
        else:
            if not eligible.equal(used):
                raise ValueError("Private supply does not match the path")
            spent = used
        if (used & ~eligible).any() or not (eligible & ~used).sum(-1).equal(
            missed[tick]
        ):
            raise ValueError("Impossible or unaccounted contact")
        available = available & ~spent
        position = cfg.box.move(position, velocity)[0]
        centers = cfg.box.move(centers, drift)[0]
    if not available.equal(binary(recorded["remaining"], available.shape)):
        raise ValueError("Final supply disagrees with consumption")


def inspect(raw, mode, scene, law, worlds, seed, index):
    if set(raw["records"]) != set(ARMS):
        raise ValueError("Require all optical and supply interventions")
    cfg = conditions(scene)
    start = geometry(raw["initial"], cfg, law, worlds)
    measures = {}
    traces = {}
    for arm in ARMS:
        entry = raw["records"][arm]
        supply, appearance, access = arm.split(".")
        totals, events = unpack(entry["trace"], start[-1], law, scene.steps)
        verify_contacts(cfg, start, events, entry, supply)
        command, _, meals, *_ = events
        traces[arm] = command, meals
        # Before any body has received a meal, no one can have a
        # distinguishing memory and no earlier surface has been depleted.
        ref, _ = traces[f"shared.{appearance}.intact"]
        counts = meals.sum(2)
        early = (counts.cumsum(0) - counts) == 0
        if not command[early].equal(ref[early]):
            raise ValueError("Actions differed before any consumption")
        measures[arm] = totals
    out = {arm + "." + k: t for arm, row in measures.items() for k, t in row.items()}
    for key in measures[ARMS[0]]:

        def value(supply, appearance, access="intact", key=key):
            return measures[f"{supply}.{appearance}.{access}"][key]

        for supply in h.FIELDS:
            for a, z in (
                ("visible", "transparent"),
                ("visible", "dark"),
                ("dark", "transparent"),
            ):
                out[f"{supply}.{a}-{z}.{key}"] = value(supply, a) - value(supply, z)
            for appearance in ("visible", "transparent"):
                out[f"{supply}.{appearance}.recall.{key}"] = value(
                    supply, appearance
                ) - value(supply, appearance, "blocked")
        for appearance in h.APPEARANCE:
            out[f"shared-private.{appearance}.{key}"] = value(
                "shared", appearance
            ) - value("private", appearance)
        out["interaction." + key] = (
            out["shared.visible-transparent." + key]
            - out["private.visible-transparent." + key]
        )
    return out
