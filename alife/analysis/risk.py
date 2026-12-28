"""Portable records of movement, intake, survival and competing needs."""

from __future__ import annotations

import base64

import torch

from alife.analysis.returning import NEEDS, interaction

CHANNELS = ("motor", "alive", "food", "damage", "energy", "integrity")


def encode(array):
    raw = array.byte()
    if not torch.equal(raw.to(array.dtype), array):
        raise ValueError("Expected exact unsigned byte measurements")
    return base64.b64encode(bytes(raw.flatten().tolist())).decode("ascii")


def decode(data, shape):
    raw = bytearray(base64.b64decode(data, validate=True))
    if len(raw) != shape.numel():
        raise ValueError("Wrong number of subjects, decisions or signals")
    return torch.frombuffer(raw, dtype=torch.uint8).long().view(shape)


def pack(record):
    """One row per possible decision, including the fatal one."""
    energy, tissue = record["reserves"].unbind(-1)
    values = torch.stack(
        (
            record["motor"],
            record["alive"],
            record["food"],
            record["damage"],
            energy,
            tissue,
        ),
        -1,
    )
    return encode(torch.where(record["active"].unsqueeze(-1), values, 0).cpu())


def unpack(data, initial, steps, scene, law):
    """Recompute both reserve balances and the death step from recorded fluxes."""
    n = initial.shape[0]
    rows = decode(data, torch.Size((steps, n, len(CHANNELS))))
    command, alive, food, damage, energy, integrity = rows.unbind(-1)
    if (alive > 1).any():
        raise ValueError("Nonbinary survival")
    alive = alive.bool()
    active = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
    meals = food // law.food
    injuries = damage // law.damage
    if (
        rows[~active].any()
        or (command > 8).any()
        or (meals > scene.surfaces).any()
        or (food != law.food * meals).any()
        or (damage != law.damage * injuries).any()
        or (injuries > meals).any()
    ):
        raise ValueError("Impossible action, postmortem activity or contact count")
    stores = law.stores
    previous = torch.cat((initial.unsqueeze(0), rows[:-1, :, -2:]))
    fuel = (previous[..., 0] + food - stores.maintenance).clamp(
        0, stores.capacity
    ) * active
    tissue = (previous[..., 1] + stores.repair - damage).clamp(
        0, stores.strength
    ) * active
    if (
        (energy != fuel).any()
        or (integrity != tissue).any()
        or (alive != (active & fuel.gt(0) & tissue.gt(0))).any()
    ):
        raise ValueError("Reserve balance or terminal decision disagrees")
    return {
        "command": command,
        "active": active,
        "alive": alive,
        "meals": meals,
        "injuries": injuries,
        "empty": active & fuel.eq(0),
        "hurt": active & tissue.eq(0),
    }


def measure(events):
    empty, hurt = events["empty"], events["hurt"]
    return {
        "lifetime": events["alive"].sum(0),
        "survived": events["alive"][-1].long(),
        "meals": events["meals"].sum(0),
        "injuries": events["injuries"].sum(0),
        "starved": (empty & ~hurt).sum(0),
        "injured": (hurt & ~empty).sum(0),
        "both": (hurt & empty).sum(0),
        "movements": events["command"].ne(0).sum(0),
    }


def through_contact(a, b):
    """With no earlier cue to distinguish them, the paths must still agree."""
    prior = a["meals"].cumsum(0) - a["meals"]
    check = (prior == 0) & a["active"]
    if any((a[k][check] != b[k][check]).any() for k in ("command", "meals")):
        raise ValueError("A decision changed before any distinguishing feedback")


def inspect_free(raw, scene, law, worlds, interventions, *, unfelt):
    if set(raw) != {"starts", *interventions}:
        raise ValueError("Missing free lives")
    start = decode(raw["starts"], torch.Size((worlds, 2)))
    if (
        (start[:, 0] < law.minimum_energy).any()
        or (start[:, 0] > law.stores.capacity).any()
        or (start[:, 1] < 1).any()
        or (start[:, 1] > law.stores.strength).any()
    ):
        raise ValueError("Illegal initial endowment")
    if unfelt and raw["intact"] != raw["no_need"]:
        raise ValueError("A blind learner used its own reserves")
    rows = {op: unpack(raw[op], start, scene.steps, scene, law) for op in interventions}
    for op in ("no_recall", "no_motor_recall", "no_gland_recall"):
        through_contact(rows["intact"], rows[op])
    return {
        op + "." + k: v for op, row in rows.items() for k, v in measure(row).items()
    }


def inspect_return(raw, scene, law, worlds, *, novel, unfelt, interventions):
    labels = ("injury", "harmless")
    if set(raw) != {
        f"{cue}.{need}.{op}" for cue in labels for need in NEEDS for op in interventions
    }:
        raise ValueError("Missing branch in the return experiment")
    output = {}
    for op in interventions:
        contact = {}
        for cue in labels:
            pair = []
            for need, endowment in NEEDS.items():
                key = f"{cue}.{need}"
                encoded = raw[key + "." + op]
                if unfelt and op == "no_need" and raw[key + ".intact"] != encoded:
                    raise ValueError("Unexpected sensitivity to current stores")
                row = unpack(
                    encoded, torch.tensor(endowment).expand(worlds, 2), 8, scene, law
                )
                stats = measure(row)
                damaging = novel or cue == "injury"
                hit = stats["meals"]
                expected = hit if need == "hungry" else 1 - int(damaging) * hit
                if (
                    (hit > 1).any()
                    or (stats["injuries"] != int(damaging) * hit).any()
                    or (stats["survived"] != expected).any()
                ):
                    raise ValueError(
                        "Wrong number or consequence of controlled contacts"
                    )
                pair.append(row)
                contact[key] = hit
                output[op + "." + key + ".contact"] = hit
                output[op + "." + key + ".survived"] = stats["survived"]
            if unfelt or op == "no_need":
                through_contact(*pair)
            output[op + "." + cue + ".change"] = (
                contact[cue + ".hungry"] - contact[cue + ".frail"]
            )
        output[op + ".interaction"] = interaction(contact)
    return output
