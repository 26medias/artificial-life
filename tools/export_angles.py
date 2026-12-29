"""Ship real family trees and recorded movements separately from the live comparison."""

import argparse
import base64
import json
from pathlib import Path

import torch

from alife.core import RandomStream
from alife.experiments import angles as a
from alife.experiments.archive import load
from alife.spatial import circle
from examples.record_roaming import FIT
from tools.angles_report import OUT, unpack
from tools.export_bloom import encode

TARGET = Path("docs/ancestry")
SHORES = 32
CFG = a.DEFAULT


def b64(data):
    return base64.b64encode(data).decode("ascii")


def packed(values, bits):
    """Pack four 2-bit commands or two 4-bit patches per byte, first in low bits."""
    if (values < 0).any() or (values >= 1 << bits).any():
        raise ValueError("Value outside compact range")
    n = 8 // bits
    z = values.contiguous().view(-1, n).long()
    return b64((z << (torch.arange(n) * bits)).sum(-1).byte().numpy().tobytes())


def landscape(model, size, seed):
    angles = torch.zeros((size, 1), dtype=torch.long)
    state = a.engine(model, "quarter", angles).start(size, seed=seed)
    b = state.groups["bodies"].body
    # A common orientation, all five potential directions. Only the two
    # inherited directions reach an animal's receptors and motor.
    points = (circle(8)[:5] * 1.2) @ b["basis"][:, 0]
    origin = b["position"][:, 0]
    stores = a.habitat.stores(b)[:, 0]
    materials = state.fields["texture"].view(size, 64, 6)
    safe = state.fields["yield"].view(size, 64)
    return origin, stores, points, materials, safe


def arenas(model):
    n = CFG.fresh
    pos, stores, points, texture, safe = landscape(model, n, CFG.evaluation)
    sights, draws = [], []
    for t in range(CFG.steps):
        rng = RandomStream(
            CFG.evaluation, "cpu", "step", str(t), "populations", "bodies"
        )
        sights.append(
            0.025
            * rng.fork("sensor").fork("measurement").normal(n, 1, 2, 6)[:SHORES, 0]
        )
        draws.append(rng.fork("controller").uniform(n, 1)[:SHORES, 0])
    return [
        {
            "position": pos[i].tolist(),
            "stores": stores[i].tolist(),
            "points": points[i].tolist(),
            "texture": encode(texture[i]),
            "harmless": safe[i].int().tolist(),
            "noise": encode(torch.stack(sights)[:, i]),
            "draws": encode(torch.stack(draws)[:, i]),
        }
        for i in range(SHORES)
    ]


def ground(model):
    result = [[] for _ in range(CFG.populations)]
    n = CFG.size * CFG.populations
    for t in range(CFG.transitions):
        pos, stores, points, texture, safe = landscape(model, n, CFG.first + t)
        slots = torch.cat([pos, stores, points.flatten(1)], -1)
        # A recording needs to draw matching materials but never invokes the
        # brain. Use a distinct color per material, preserving the harm mask.
        index = texture[:, :, 0].sort(-1).values
        new = index[:, 1:] != index[:, :-1]
        rank = torch.cat((torch.zeros_like(index[:, :1]), new), 1).cumsum(-1)
        ids = rank.gather(1, torch.searchsorted(index, texture[:, :, 0].contiguous()))
        if ids.max() > 5:
            raise ValueError("Unknown material field")
        codes = ids.long() + 8 * safe.long()
        for p, rows in enumerate(result):
            block = slice(p * CFG.size, (p + 1) * CFG.size)
            rows.append(
                {"bodies": encode(slots[block]), "patches": packed(codes[block], 4)}
            )
    return result


def family(item, p):
    n = CFG.populations * CFG.size
    block = slice(p * CFG.size, (p + 1) * CFG.size)

    def read(row, key):
        return b64(unpack(row[key], n, 255)[block])

    entries = []
    for g in item["generations"]:
        entry = {"angles": read(g, "angle"), "parents": read(g, "parent")}
        if "lives" in g:
            life = g["lives"]
            commands = torch.frombuffer(
                bytearray(unpack(life["commands"], CFG.steps * n, 2)), dtype=torch.uint8
            )
            entry.update(
                steps=read(life, "steps"),
                alive=read(life, "survivors"),
                actions=packed(commands.view(CFG.steps, n)[:, block].T, 2),
            )
        entries.append(entry)
    entries.append({"angles": read(item, "final")})
    return entries


def save(path, data, check):
    text = json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    if check:
        if text != path.read_text():
            raise ValueError(f"Stale browser data {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


@torch.inference_mode()
def export(check=False):
    torch.set_num_threads(1)
    model = a.r.h.read(a.r.ROOT, "immediate", FIT)
    source = load(OUT / "generations" / f"{FIT}.json.gz")
    if any(source[k] != v for k, v in a.metadata(FIT, CFG).items()):
        raise ValueError("Network or world mismatch")
    raw = source["populations"]
    summary = json.loads((OUT / "summary.json").read_text())
    header = {
        "version": 1,
        "network": FIT,
        "steps": CFG.steps,
        "size": CFG.size,
        "changes": CFG.transitions,
    }
    save(
        TARGET / "shores.json",
        {
            **header,
            "worlds": arenas(model),
            "example": 20,
            "opposite": {k: row[-1][3] for k, row in summary["frequencies"].items()},
        },
        check,
    )
    terrain = ground(model)
    raw["neutral"] = load(OUT / "neutral.json.gz")
    for p, rows in enumerate(terrain):
        payload = {
            **header,
            "population": p + 1,
            "grounds": rows,
            "trees": {k: family(v, p) for k, v in raw.items()},
        }
        save(TARGET / f"{p + 1}.json", payload, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    export(parser.parse_args().check)
