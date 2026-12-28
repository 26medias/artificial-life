"""Replay a single record transfer before a familiar material returns."""

import argparse
from pathlib import Path

import torch

from alife.analysis.recording import save
from alife.experiments import escape, recall
from alife.experiments.evaluate_escape import Assay, Encounter
from examples.record_contact import update_catalog
from examples.record_escape import compare_paths, record_path

SEED = 186301


def exchange(prior):
    return recall.switched(prior, "-+++")


@torch.inference_mode()
def recording(root=recall.ROOT, *, fit=recall.SEEDS[0], seed=SEED):
    """Find the first injured individual whose escape depends on this record."""
    model = escape.read(root, "history", fit)
    probe = Encounter(Assay(pairs=32, pair_seed=seed), "cpu")
    trial = recall.TESTS["familiar"]
    history = probe.histories(model, (8,))[8]
    original = probe.run_path(model, history, trial)
    moved = probe.run_path(model, exchange(history), trial)
    changed = (original["time"][1] > probe.horizon) & (
        moved["time"][1] <= probe.horizon
    )
    if not changed.any():
        raise ValueError("No loss of escape after exchange among these 32 pairs")
    j = int(changed.nonzero()[0, 0])
    _, left = record_path(model, probe, j, trial)
    _, right = record_path(model, probe, j, trial, history_map=exchange)
    pair = compare_paths(
        "A different memory of the same contact",
        ("Injury record", left),
        ("Gain record", right),
        note="Both copies were hurt. At tick 14 the right copy receives the contact record of a twin that gained from the same material. Its other memories and body stay in place.",
        extent=2.8,
        elapsed=probe.conditioning + 8 + 3,
        selection=f"CPU example with fit {fit} and seed {seed}. Pair {j + 1} was the first of 32 to lose an escape after the exchange. This example is separate from the measured sample.",
    )
    pair["landmarks"][2][1] = "Record exchanged"
    return pair


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=recall.ROOT)
    parser.add_argument("--fit", type=int, default=recall.SEEDS[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=Path("runs/recall-view"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    item = recording(args.root, fit=args.fit, seed=args.seed)
    save(args.out / "recall.json", item)
    update_catalog(
        args.out,
        [
            {
                "file": "recall.json",
                "title": item["name"],
                "group": "Individual learning",
            }
        ],
        "recall.json",
    )
    print(item["guide"][0])
    for panel in item["panels"]:
        print(panel["title"], panel["frames"][17][1], panel["frames"][-1][1])
