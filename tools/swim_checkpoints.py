"""Recover the swimming networks as they were during the original training.

The training curve, final parameters and eye must agree with the archived
run. Earlier parameters are saved from the optimizer, never interpolated.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import torch

from alife.analysis.measurements import floats
from alife.experiments import risk
from alife.experiments.archive import load, save
from tools import export_creatures as export

BATCHES = tuple(range(0, 1201, 100))
OUT = Path("docs/brains/swimming")
POLICIES = Path("results/risk/policies")


def traces(seed):
    eye = load(risk.ROOT / f"history-{seed - 38000}.json.gz")
    source = load(POLICIES / f"buffered-{seed}.json.gz")["policy"]
    errors = [x[eye["metrics"].index("binary")] for x in eye["curve"]]
    return {
        "frames": eye["camera"]["frames"],
        "horizon": eye["camera"]["horizon"],
        "clips": eye["fit"]["worlds"] * len(errors),
        "contactLoss": [fmean(errors[i : i + 50]) for i in range(0, len(errors), 50)],
        "steps": source["settings"]["scene"]["steps"],
        "worlds": source["settings"]["fit"]["worlds"],
        "interval": risk.REPORT,
        "alive": [x["lifetime"] for x in source["curve"]],
    }


def motor(model):
    # Keep all learned connections used at inference. The value estimate is
    # training-only. All the other exported fields come from the shared eye,
    # the body or the specified equations for the internal signals.
    weights = export.parameters(model)
    return {k: weights[k] for k in risk.weights(model) if k in weights}


def header(seed):
    source = export.OUT / f"{seed}.json"
    if load(source) != export.build(seed):
        raise ValueError("Shared eye or steering differs from the original run")
    return {
        "format": "artificial-life/swimming/1",
        "seed": seed,
        "source": sha256(source.read_bytes()).hexdigest(),
        "training": traces(seed),
    }


def reproduce(seed):
    data = header(seed)
    stages = {}

    def capture(n, model):
        if n in BATCHES:
            stages[str(n)] = motor(model)

    actual = risk.train(
        seed, "buffered", device="cuda", graph=True, checkpoint=capture, verbose=True
    )
    if actual != load(POLICIES / f"buffered-{seed}.json.gz")["policy"]:
        raise ValueError("Expected the exact original trajectory and final network")
    return {**data, "stages": stages}


def audit(seed, data):
    if {k: v for k, v in data.items() if k != "stages"} != header(seed):
        raise ValueError("Wrong training record")
    model = risk.create(seed, "buffered")
    shape = {k: v.shape for k, v in risk.weights(model).items()}
    first = motor(model)
    last = motor(risk.read(POLICIES, "buffered", seed))
    stages = data["stages"]
    if set(stages) != {str(i) for i in BATCHES}:
        raise ValueError("Missing stage")
    if stages["0"] != first or stages[str(BATCHES[-1])] != last:
        raise ValueError("Expected both training endpoints")
    for stage in stages.values():
        if stage.keys() != first.keys():
            raise ValueError("Expected the same connections in every stage")
        for k, raw in stage.items():
            floats(raw, shape[k])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--seeds", type=int, nargs="+", choices=risk.SEEDS, default=risk.SEEDS
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--mode", choices=("audit", "train", "repeat"), default="audit")
    args = ap.parse_args()
    torch.set_num_threads(2)
    for seed in args.seeds:
        path = args.out / f"{seed}.json"
        result = load(path) if args.mode == "audit" else reproduce(seed)
        audit(seed, result)
        if args.mode == "train":
            save(path, result)
        elif args.mode == "repeat" and result != load(path):
            raise ValueError("An intermediate stage changed")
        print(args.mode, seed, len(result["stages"]), "stages verified", flush=True)


if __name__ == "__main__":
    main()
