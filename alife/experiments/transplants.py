"""Intervene once on private memory immediately before a material returns."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path

import torch

from alife.analysis.factorial import contrasts, levels, transplant
from alife.experiments.approach import Probe, Return
from alife.experiments.evaluate_navigation import save
from alife.experiments.navigation import SEEDS, read
from alife.experiments.priors import LAWS
from alife.habitats.encounters import Passage

GROUPS = {
    "association": ("keys", "effects", "occupied"),
    "recurrent": ("working",),
    "plastic": ("weights",),
    "regulator": ("history", "phase", "drive", "pool"),
}
SEED = 718103
DELAYS = (1, 8, 32, 96)
LEVELS = levels(GROUPS)


def measures(values):
    """Summaries, with paired uncertainty across worlds, for one metric."""
    x = values.cpu().double()
    if x.shape[0] != len(LEVELS) or x.shape[1] < 2 or not x.isfinite().all():
        raise ValueError("Malformed intervention data")
    terms = contrasts(x, GROUPS)
    natural = x[0] - x[-1]
    odd = sum(v for k, v in terms.items() if len(k) % 2)
    torch.testing.assert_close(odd, natural, atol=1e-9, rtol=1e-9)

    def paired(v):
        return {"mean": v.mean().item(), "se": (v.std() / len(v) ** 0.5).item()}

    return {
        "cells": x.mean(1).tolist(),
        "intact": paired(natural),
        "terms": {".".join(k): paired(v) for k, v in terms.items()},
    }


@torch.no_grad()
def probe_states(probe, model, history):
    """Test after blank ticks. No current sensory difference may reveal history."""
    if history.tick <= probe.conditioning or history.body["feedback"].any():
        raise ValueError("Present feedback must be blank")
    n = probe.worlds
    trials = {"familiar": Return(), "novel": Return(novel=True)}
    raw = {k: {m: {} for m in ("contact", "radial")} for k in trials}
    for stimulus in trials.values():
        sight = probe.course.eye.observe(
            probe.returning(history, stimulus), history.body
        )
        if not all(torch.equal(v[:n], v[n:]) for v in sight.values()):
            raise RuntimeError("Unmatched probe scene")
    for j, code in enumerate(LEVELS[: len(LEVELS) // 2]):
        past = replace(history, memory=transplant(history.memory, GROUPS, code))
        for name, test in trials.items():
            response = probe.run(model, past, test)
            for metric, pairs in raw[name].items():
                pairs[code], pairs[LEVELS[-j - 1]] = response[metric].unbind(0)
    table = {}
    records = {}
    for name, metrics in raw.items():
        cells = {
            k: torch.stack([pairs[code] for code in LEVELS]).cpu()
            for k, pairs in metrics.items()
        }
        table[name] = {k: measures(v) for k, v in cells.items()}
        records[name] = cells["contact"].to(torch.uint8).tolist()
    return table, records


def study(roots, out, device, *, seeds=SEEDS, worlds=2048, delays=DELAYS):
    p = Probe(worlds, device, seed=SEED)
    records = []
    for seed in seeds:
        for law, folder in roots.items():
            brain, meta = read(folder / f"hybrid-{seed}.json.gz", device)
            if (
                meta["method"] != "hybrid"
                or meta["seed"] != seed
                or Passage(**meta["world"]).prior != law
            ):
                raise ValueError("Inconsistent training data")
            states = p.histories(brain, delays)
            rows, ledgers = {}, {}
            for delay in delays:
                rows[str(delay)], ledgers[str(delay)] = probe_states(
                    p, brain, states[delay]
                )
            save(out / f"{law}-{seed}.json.gz", ledgers)
            records.append({"seed": seed, "prior": law, "delays": rows})
            main = rows[str(8 if 8 in delays else delays[0])]
            print(
                seed,
                law,
                *[
                    str(
                        [round(trial["contact"]["terms"][k]["mean"], 3) for k in GROUPS]
                    )
                    for trial in main.values()
                ],
                flush=True,
            )
    data = {
        "seed": SEED,
        "worlds": worlds,
        "delays": delays,
        "groups": list(GROUPS),
        "levels": LEVELS,
        "torch": str(torch.__version__),
        "device": str(device),
        "records": records,
    }
    save(out / "summary.json", data)
    return data


def audit(root):
    data = json.loads((root / "summary.json").read_text())
    if data["levels"] != list(LEVELS) or data["groups"] != list(GROUPS):
        raise ValueError("Unknown design")
    for row in data["records"]:
        with gzip.open(root / f"{row['prior']}-{row['seed']}.json.gz", "rt") as f:
            raw = json.load(f)
        if set(raw) != {str(i) for i in data["delays"]}:
            raise ValueError("Missing delay")
        for d, items in raw.items():
            for name in ("familiar", "novel"):
                x = torch.tensor(items[name])
                if (
                    x.shape != (len(LEVELS), data["worlds"])
                    or not ((x == 0) | (x == 1)).all()
                ):
                    raise ValueError("Invalid binary contacts")
                if measures(x) != row["delays"][d][name]["contact"]:
                    raise RuntimeError("Contact effects differ from raw observations")
    return len(data["records"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("runs/navigation"))
    p.add_argument("--root", type=Path, default=Path("runs/priors"))
    p.add_argument("--out", type=Path, default=Path("runs/transplants"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--laws", nargs="+", choices=LAWS, default=LAWS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--worlds", type=int, default=2048)
    p.add_argument("--delays", nargs="+", type=int, default=DELAYS)
    p.add_argument(
        "--audit", action="store_true", help="Only check existing files in --out"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.audit:
        roots = {
            law: args.base if law == "balanced" else args.root / law
            for law in args.laws
        }
        study(
            roots,
            args.out,
            args.device,
            seeds=args.seeds,
            worlds=args.worlds,
            delays=args.delays,
        )
    print("Verified", audit(args.out), "factorial evaluations.")
