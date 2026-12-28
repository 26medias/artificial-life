"""Conditional drift diagnostics and sampling variation for the same world indices."""

import argparse
from pathlib import Path

import torch

from alife.experiments.archive import load, save
from alife.experiments.navigation import SEEDS
from tools.audit_capacity import analyze, tensor

GENERATOR_SEED = 882169
DRAWS = 131072
BOOTSTRAPS = 16384


def pedigree(root, policies):
    inherited = None
    living, ratios, traits = [], [], {"memory_capacity": [], "marker": []}
    for s in policies:
        for law in ("stable", "random"):
            raw = load(root / f"{law}-inherited-{s}.json.gz")
            n, h, t, curves = analyze(raw)
            codes = {k: tensor(a) for k, a in raw["founders"].items()}
            if inherited is None:
                inherited = codes
            else:
                torch.testing.assert_close(inherited, codes, rtol=0, atol=0)
            living.append(n[-1] > 0)
            ratios.append(h["lineage"][-1] / n[-1, :, None].clamp_min(1))
            for k in traits:
                traits[k].append(curves[k][-1])
    live = torch.stack(living).unflatten(0, (-1, 2)).all(1)
    if not live.any(1).all():
        raise ValueError("No surviving pairs for one or more models")

    def paired(x):
        stable, random = torch.stack(x).unflatten(0, (-1, 2)).unbind(1)
        return stable - random

    return inherited, live, paired(ratios), {k: paired(v) for k, v in traits.items()}


def interval(x):
    return torch.quantile(x, x.new_tensor([0.025, 0.975])).tolist()


def describe(observed, reference):
    count = int((reference.abs() >= abs(observed) - 1e-12).sum())
    return {
        "observed": float(observed),
        "central_95": interval(reference),
        "tail_count": count,
        "two_sided": (count + 1) / (len(reference) + 1),
    }


def bootstrap(values, live, draws, gen):
    # The shared resampling unit is a world index, with all fits and both laws.
    worlds = live.shape[1]
    answers = []
    for start in range(0, draws, 1024):
        index = torch.randint(worlds, (min(1024, draws - start), worlds), generator=gen)
        counts = live[:, index].sum(2)
        if not counts.all():
            raise ValueError("Resampled all extinct pairs")
        answers.append(((values * live)[:, index].sum(2) / counts).mean(0))
    return torch.cat(answers)


def diagnostics(inherited, live, shares, differences, *, draws=DRAWS, boots=BOOTSTRAPS):
    n = live.shape[1]
    if shares.shape != (*live.shape, 9):
        raise ValueError("Expected one family per initial dose")
    gen = torch.Generator().manual_seed(GENERATOR_SEED)
    # Collapse across fits only after weighting within each fit.
    weights = live.double() / live.sum(1, keepdim=True) / len(live)
    by_family = (shares * weights[..., None]).sum(0)
    by_world = (differences["marker"] * weights).sum(0)
    reflection = (
        2 * torch.randint(2, (draws, n), generator=gen, dtype=torch.int8) - 1
    ).double() @ by_world
    reference = []
    for start in range(0, draws, 512):
        ranks = torch.rand(
            min(512, draws - start), n, 9, generator=gen, dtype=torch.float64
        ).argsort(-1)
        reference.append((ranks * by_family).sum((1, 2)))
    permutation = torch.cat(reference)
    result = {
        "draws": draws,
        "bootstrap_draws": boots,
        "seed": GENERATOR_SEED,
        "matched_pairs": live.sum(1).tolist(),
        "marker_reflection": describe(by_world.sum(), reflection),
        "traits": {},
    }
    for k, diff in differences.items():
        founders = (shares * inherited[k]).sum(-1)
        expressed = (diff * weights).sum()
        initial = (founders * weights).sum()
        distribution = bootstrap(diff, live, boots, gen)
        result["traits"][k] = {
            "founders": describe(initial, permutation),
            "expressed": float(expressed),
            "transmission_gap": float(expressed - initial),
            "paired_world_95": interval(distribution),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/capacity"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = diagnostics(*pedigree(args.root / "raw", SEEDS))
    path = args.root / "founders.json"
    if args.write:
        save(path, output)
    elif path.exists() and output != load(path):
        raise RuntimeError("Inconsistent drift check")
    print(output)
