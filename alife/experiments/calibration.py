"""Does unlabeled calibration in another world improve sensory transfer?"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from alife.experiments.perception import FAMILIAR, Projection, errs, rollout
from alife.retina import fit, samples

NEW_MATERIAL = (0.83, 0.19, 0.62, 0.65, 0.27)
SEEDS = [991, 1061, 1409, 2029, 2339]


def pooled(source, target, seed):
    """Paired models draw the same minibatch indices from equal-sized pools."""
    g = torch.Generator().manual_seed(seed)
    index = torch.randperm(len(source), generator=g)[: len(source) // 4]
    replacement = torch.randperm(len(target), generator=g)[: len(index)]
    if len(index) != len(replacement):
        raise ValueError("Too few distinct calibration samples")
    mixed = source.clone()
    mixed[index] = target[replacement]
    return mixed


def run(path, device, seeds=SEEDS, updates=1800):
    train, test = samples(path)
    _, additional = rollout(12, 0.71, 24, 128, 15233, "cpu")
    _, varied = rollout(12, 0.71, 24, 128, 15233, "cpu", material_seed=389)
    mixed = pooled(train, additional, 16763)
    diverse = pooled(train, varied, 16763)
    physical = [0, 4, 5, 8, 9, 10, 11]
    torch.testing.assert_close(
        additional[:, physical], varied[:, physical], atol=0, rtol=0
    )
    # Keep sensing and scoring on CPU so only the optimizer changes by device.
    sets = {"synthetic": test}
    for name, material in [("familiar", FAMILIAR), ("novel", NEW_MATERIAL)]:
        _, sets[name] = rollout(24, 0.55, 32, 128, 17161, "cpu", material=material)

    _, sets["randomized"] = rollout(24, 0.55, 32, 128, 17161, "cpu", material_seed=7699)
    for key in ["novel", "randomized"]:
        torch.testing.assert_close(
            sets["familiar"][:, physical], sets[key][:, physical], atol=0, rtol=0
        )

    def score(model):
        with torch.no_grad():
            return {k: errs(model, x) for k, x in sets.items()}

    out = {
        "device": device,
        "torch": str(torch.__version__),
        "seeds": seeds,
        "updates": updates,
        "data": {},
    }
    for name, source in [("synthetic", train), ("mixed", mixed), ("diverse", diverse)]:
        results = {"pca8": score(Projection(source, 8)), "neural8": []}
        x = source.to(device)
        for seed in seeds:
            scores = score(fit(x, seed, updates=updates).cpu())
            results["neural8"].append({"seed": seed, **scores})
            print(
                name,
                seed,
                {k: round(v["mse"], 6) for k, v in scores.items()},
                flush=True,
            )
        out["data"][name] = results
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/calibration.json"))
    p.add_argument("--data", type=Path, default=Path("runs/rays.bin"))
    args = p.parse_args()
    torch.set_num_threads(2)
    result = run(args.data, args.device)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
