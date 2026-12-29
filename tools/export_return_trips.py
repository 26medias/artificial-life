"""Export steering weights and matched fields for replay in a local simulator."""

import argparse
import json
from pathlib import Path

from alife.experiments import evaluate_return_trips as e
from alife.experiments import return_trips as tr
from alife.experiments.archive import load

SIZE = 24
OUT = Path("docs/return-trips.json")


def export(root=tr.ROOT, *, pilots_only=False):
    seeds = tr.PILOTS if pilots_only else tr.PILOTS + tr.SEEDS
    weights = {
        seed: {k: load(tr.path(root, seed, k))["weights"] for k in tr.HISTORY}
        for seed in seeds
    }
    source = tr.pair(*e.TEST)
    n = e.TEST[0]
    fields = [
        {
            label: {k: v[i + offset].tolist() for k, v in source.items()}
            for label, offset in (("lower", 0), ("upper", n))
        }
        for i in range(SIZE)
    ]
    return {
        "version": 1,
        "seeds": list(seeds),
        "controllers": weights,
        "fields": fields,
        "summary": None if pilots_only else load(root / "summary.json"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=tr.ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--pilots-only", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    raw = (
        json.dumps(
            export(a.root, pilots_only=a.pilots_only),
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    if a.check:
        if raw != a.out.read_text():
            raise ValueError("Refresh the weights, measurements and layouts")
    else:
        a.out.write_text(raw)
    print(len(raw), "characters")
