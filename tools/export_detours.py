"""A small, deterministic selection of fields and actual training histories."""

import argparse
import json
from pathlib import Path

from alife.experiments import detours as d
from alife.experiments import evaluate_detours as e
from alife.experiments.archive import load

OUT = Path("docs/detours.json")
SIZE = 24


def export(root=d.ROOT):
    fields = {}
    for kind in d.FIELDS:
        batch = e.field(kind)
        fields[kind] = [
            {k: x[i].tolist() for k, x in batch.items()} for i in range(SIZE)
        ]
    controllers = {}
    for n in d.PILOT + d.SEEDS:
        key = str(n)
        controllers[key] = {}
        for kind in d.MIX:
            data = load(d.path(root, n, kind))
            if n in d.PILOT and kind == "mixed":
                series = []
                d.optimize(n, kind, stored=data, centers=series)
                controllers[key]["centers"] = series
            controllers[key][kind] = data["weights"]
    return {
        "version": 1,
        "fields": fields,
        "controllers": controllers,
        "steps": e.HORIZON,
        "brains": list(d.PILOT + d.SEEDS),
        "summary": load(root / "summary.json"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = json.dumps(export(), separators=(",", ":"), allow_nan=False) + "\n"
    if args.check:
        if OUT.read_text() != raw:
            raise ValueError("Regenerate the neural circuits and fields")
    else:
        OUT.write_text(raw)
    print(len(raw), "characters")
