"""Rebuild a pair from archived genes, then change what reaches their receptors."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from alife.core import FounderGenome
from alife.core.trace import Life, write_life
from alife.experiments.evaluate_origin import BITS, factorial
from alife.experiments.origin import CONDITIONS, SEEDS, Design, read
from alife.habitats.signaling import GROUP, build


def founders(path, population, pair):
    genes, report = read(path)
    design = Design(**report["design"])
    if not 0 <= population < design.worlds or not 0 <= pair < design.population // 2:
        raise ValueError("Population or pair outside the archived cohort")
    chosen = {
        k: v[population : population + 1, 2 * pair : 2 * pair + 2]
        for k, v in genes.items()
    }
    cfg, brain, genome = design.setup(report["arm"])
    return cfg, brain, FounderGenome(genome, chosen)


@torch.inference_mode()
def compare(path, population=0, pair=0, *, out=None):
    cfg, brain, genome = founders(path, population, pair)
    plan = factorial(1)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    results = {}
    for treatment, isolate in (("shared", False), ("private", True)):
        engine = build(replace(cfg, isolated=isolate), brain, genome=genome, debug=True)
        state = engine.start(len(BITS), seed=113)
        assert not state.groups[GROUP].memory["activity"].any()
        # Set the physical surfaces and their effects before the first tick.
        # Each pair sees exactly the same 32 layouts in both treatments.
        positions = state.groups[GROUP].body["position"]
        state.fields.update(vars(plan))
        state.fields["substrate"] = cfg.grid.deposit(
            torch.zeros_like(state.fields["substrate"]),
            positions,
            plan.first.unsqueeze(-1),
            linear=False,
        )
        for t in range(cfg.steps):
            step = engine(state)
            if out is not None:
                # Cases 0 and 16 differ only in which material is beneficial.
                for world in (0, len(BITS) // 2):
                    with (out / f"{treatment}-{world}.jsonl").open(
                        "w" if t == 0 else "a"
                    ) as stream:
                        for uid in range(2):
                            write_life(stream, Life(GROUP, world, uid), state, step)
            state = step.state
        success = step.records[GROUP].events["touch"][..., 0].long()
        exposed = plan.first.ne(0)
        results[treatment] = torch.where(exposed, success, success * 2).sum(-1)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/origin/policies"))
    p.add_argument("--seed", type=int, default=SEEDS[0])
    p.add_argument("--condition", choices=CONDITIONS, default="siblings")
    p.add_argument("--population", type=int, default=0)
    p.add_argument("--pair", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/inheritance"))
    args = p.parse_args()
    torch.set_num_threads(2)
    path = args.root / f"{args.condition}-{args.seed}.json.gz"
    print(path, "population", args.population, "pair", args.pair)
    for condition, result in compare(
        path, args.population, args.pair, out=args.out
    ).items():
        print(
            condition,
            "exposed",
            int((result % 2).sum()),
            "neighbor",
            int((result // 2).sum()),
            "out of",
            len(result),
        )
    print("Paired histories saved to", args.out)
