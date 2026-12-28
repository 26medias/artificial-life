"""Compare free movement and matched return encounters across two devices."""

import argparse
import gzip
import json
from pathlib import Path

import torch


def compare(base, other):
    a, b = [json.loads((p / "summary.json").read_text()) for p in (base, other)]
    for key in ("worlds", "free_seed", "probe_seed", "columns"):
        if a[key] != b[key]:
            raise ValueError(f"Unmatched {key}")
    if a["configs"]["standard"] != b["configs"]["standard"]:
        raise ValueError("Unmatched habitat")
    pairs = [(r["method"], r["seed"]) for r in b["records"]]
    available = {(r["method"], r["seed"]) for r in a["records"]}
    if not pairs or len(set(pairs)) != len(pairs) or not available.issuperset(pairs):
        raise ValueError("Missing or duplicate fit")
    stats = {
        "fits": len(pairs),
        "worlds": b["worlds"],
        "reference": a["device"],
        "replication": b["device"],
        "free_total": len(pairs) * b["worlds"],
        "return_total": 4 * len(pairs) * b["worlds"],
        "free_differences": 0,
        "columns": a["columns"],
        "examples": [],
        "return_differences": 0,
        "max_probability_or_projection_error": 0.0,
    }
    for tag, seed in pairs:
        records = []
        for root in (base, other):
            with gzip.open(root / f"{tag}-{seed}.json.gz", "rt") as f:
                records.append(json.load(f))
        x, y = [torch.tensor(t["cases"]["standard"]) for t in records]
        different = (x != y).any(-1).nonzero().flatten()
        stats["free_differences"] += len(different)
        for i in different[: 10 - len(stats["examples"])].tolist():
            stats["examples"].append(
                {
                    "method": tag,
                    "seed": seed,
                    "world_index": i,
                    "reference": x[i].tolist(),
                    "replication": y[i].tolist(),
                }
            )
        for scene in ("familiar_8", "novel_8"):
            x, y = [t["probe"][scene] for t in records]
            diffs = {
                k: torch.tensor(x[k], dtype=torch.float64)
                - torch.tensor(y[k], dtype=torch.float64)
                for k in x
            }
            stats["return_differences"] += int(
                ((diffs["time"] != 0) | (diffs["contact"] != 0)).sum()
            )
            key = "max_probability_or_projection_error"
            stats[key] = max(
                stats[key],
                *(
                    float(diffs[k].abs().max())
                    for k in ("rest", "transverse", "radial")
                ),
            )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replication", type=Path)
    p.add_argument("--base", type=Path, default=Path("results/navigation/evaluation"))
    args = p.parse_args()
    print(json.dumps(compare(args.base, args.replication), indent=2, allow_nan=False))
