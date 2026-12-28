"""Check tracer intervention reports against saved per-world actions."""

import argparse
from pathlib import Path

import torch

from alife.experiments.archive import load
from alife.experiments.evaluate_signaling import (
    DISTANCES,
    SCALE,
    STAGES,
    WORLD_SEED,
    measures,
)
from alife.experiments.signaling import conditions


def audit(root):
    report = load(root / "summary.json")
    n = report["worlds"]
    if n < 2 or report["scale"] != SCALE or report["seed"] != WORLD_SEED:
        raise ValueError("Unknown measurement design")
    fits = [(v["condition"], v["seed"]) for v in report["records"]]
    if not fits or len(set(fits)) != len(fits):
        raise ValueError("Expected distinct evaluations")
    seeds = {s for _, s in fits}
    configs = conditions()
    if any((k, s) not in fits for k, _ in fits for s in seeds):
        raise ValueError("Incomplete training comparison")
    for r in report["records"]:
        name, seed = r["condition"], r["seed"]
        cfg, _ = configs[name]
        raw = load(root / f"{name}-{seed}.json.gz")
        ledger = {k: torch.tensor(v) for k, v in raw.items()}
        if any(t.shape != (2, n, 2, 3) for t in ledger.values()):
            raise ValueError("Malformed per-world data")
        if measures(ledger, cfg) != r["primary"]:
            raise ValueError(f"Primary measurements disagree for {name}-{seed}")
        p = r["primary"]["coupled"]["neighbor"]["expected"]["mean"]
        for label, values in (("distance", DISTANCES), ("decision", STAGES)):
            tests = r["transfer"][label]
            if set(tests) != {str(v) for v in values}:
                raise ValueError("Missing timing or distance")
            if abs(tests[str(getattr(cfg, label))]["neighbor"]["mean"] - p) > 1e-6:
                raise ValueError("Home condition does not reproduce")
            for key in values:
                distance = cfg.distance if label == "decision" else key
                decision = cfg.decision if label == "distance" else key
                if (
                    decision <= distance
                    and abs(tests[str(key)]["neighbor"]["mean"] - 0.5) > 1e-6
                ):
                    raise ValueError("Transmission faster than diffusion")
        if name.startswith("shared-"):
            if set(r["partners"]) != {str(s) for s in seeds}:
                raise ValueError("Missing partners")
            if abs(r["partners"][str(seed)]["neighbor"] - p) > 1e-6:
                raise ValueError("Clone cross-play failed")
        if any(not 0 <= x <= 1 for x in r["pulse"].values()):
            raise ValueError("Invalid response probability")
    return len(fits), n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=Path("results/signaling/evaluation")
    )
    torch.set_num_threads(2)
    count, n = audit(p.parse_args().root)
    print(f"Verified {count} fits in {n} pairs of worlds per condition.")
