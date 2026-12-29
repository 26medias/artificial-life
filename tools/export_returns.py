"""Export recorded movements for every follow-up in the approach test."""

import argparse
import base64
import hashlib
import json
import struct
from pathlib import Path

import torch

from alife.analysis import sites as a
from alife.analysis.measurements import decode
from alife.experiments import sites as study
from alife.experiments.archive import load
from alife.probes.approaches import ROUTES, approach

SOURCE = Path("results/sites/approaches")
OUT = Path("docs/returns")
METRICS = (
    "score",
    "correct",
    "wrong",
    "miss",
    "tie",
    "both",
    "opposite",
    "first_site",
    "second_site",
)
SYSTEMS = tuple(f"{g}.{c}" for g in a.FITS for c in a.ARMS) + ("repeat", *a.p.MODES)


def b64(data):
    return base64.b64encode(data).decode("ascii")


def commands(x):
    """Lossless two-bit storage in sequence order, first command in low bits."""
    if x.numel() % 4 or x.min() < 0 or x.max() > 3:
        raise ValueError("Expected whole groups of four commands on the plane")
    y = x.reshape(-1, 4).long()
    return b64(bytes((y << torch.arange(0, 8, 2)).sum(1).tolist()))


def geometry(trials):
    """Keep actual two-dimensional world coordinates and all execution noise."""
    raw = bytearray()
    for t in trials:
        numbers = [
            v * a.p.SCALE for point in (*t.motors, *t.sites, *t.gusts) for v in point
        ]
        if len(numbers) != 24 or any(x != int(x) for x in numbers):
            raise ValueError("Off-scale replay")
        raw.extend(struct.pack("<24i", *map(int, numbers)))
    return b64(raw)


def export(seed, root, summary):
    idx = summary["seeds"].index(seed)
    location = root / f"{seed}.json.gz"
    raw = load(location)
    n = raw["settings"]["count"]
    if n != study.COUNT or raw["settings"]["bodies"] != {"plane": seed + 720000}:
        raise ValueError("Wrong route schedule")
    cases = approach(seed + 720000, n)
    geometry_data = geometry(cases[ROUTES[0]])
    paths, stats = {}, {}
    for route in ROUTES:
        trials = cases[route]
        history = raw["tests"][route]
        if (
            history["host"] != hashlib.sha256(repr(trials).encode()).hexdigest()
            or geometry(trials) != geometry_data
            or set(history["commands"]) != set(SYSTEMS)
        ):
            raise ValueError("Unmatched worlds or missing controller")
        guide = torch.tensor([t.guide[-4:] for t in trials])
        policies = {}
        stats[route] = {}
        for arm in SYSTEMS:
            item = history["commands"][arm]
            row = a.check_commands(
                trials,
                item,
                hide=arm in ("uniform", "last", "repeat") or arm.endswith(".hide"),
                locations=True,
            )
            for k in METRICS:
                if row[k] != summary["fits"][f"{route}.{arm}.{k}"][idx][0]:
                    raise ValueError("Data disagree with the reference scores")
            stats[route][arm] = [row[k] for k in METRICS]
            policies[arm] = commands(decode(item, torch.Size((4, n, a.p.MOVES))))
        paths[route] = {"incoming": commands(guide), "policies": policies}
    source = hashlib.sha256(location.read_bytes()).hexdigest()
    record = {"seed": seed, "source": source, "geometry": geometry_data, "paths": paths}
    return {"seed": seed, "source": source, "scores": stats}, record


def publish(item, path, check):
    payload = (json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if check:
        if path.read_bytes() != payload:
            raise ValueError(f"Stale replay data in {path}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)
    return len(payload)


def build(root=SOURCE, out=OUT, *, check=False):
    summary = load(root / "summary.json")
    if tuple(summary["seeds"]) != study.SEEDS or summary["development"] != [
        study.SEEDS[0]
    ]:
        raise ValueError("Use every follow-up and exclude the pilot")
    rows = []
    total = 0
    for seed in study.SEEDS[1:]:
        item, record = export(seed, root, summary)
        rows.append(item)
        total += publish(record, out / f"{seed}.json", check)
    overview = {
        "format": "artificial-life/returns/1",
        "count": study.COUNT,
        "scale": a.p.SCALE,
        "radius": a.p.RADIUS,
        "moves": a.p.MOVES,
        "routes": ROUTES,
        "systems": SYSTEMS,
        "metrics": METRICS,
        "fits": rows,
    }
    total += publish(overview, out / "index.json", check)
    print(len(rows), "paired fits,", total, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    build(check=args.check)
