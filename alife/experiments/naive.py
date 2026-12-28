"""Measure a first encounter at the same age as the return probe."""

import argparse
from pathlib import Path

import torch

from alife.experiments.approach import Probe, Return
from alife.experiments.archive import save
from alife.experiments.navigation import METHODS, SEEDS, read


@torch.no_grad()
def study(root, out, worlds=2048, device="cpu", seeds=SEEDS):
    probe = Probe(worlds, device)
    rows = []
    for seed in seeds:
        for method in METHODS:
            policy, data = read(root / f"{method}-{seed}.json.gz", device)
            if data["seed"] != seed or data["method"] != method:
                raise ValueError("Mismatched fit")
            history = probe.histories(policy, (8,), exposed=False)[8]
            values = probe.run(policy, history, Return())
            row = {"seed": seed, "method": method}
            raw = {}
            for key in ("contact", "time", "radial", "transverse", "rest"):
                a, b = values[key].cpu()
                torch.testing.assert_close(a, b)
                row[key] = a.double().mean().item()
                raw[key] = a.tolist()
            rows.append(row)
            save(out / f"{method}-{seed}.json.gz", raw)
            print(
                seed,
                method,
                round(row["contact"], 4),
                round(row["radial"], 4),
                flush=True,
            )
    save(
        out / "summary.json", {"worlds": worlds, "device": str(device), "records": rows}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/naive"))
    p.add_argument("--root", type=Path, default=Path("results/navigation/policies"))
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out, args.worlds, args.device)
