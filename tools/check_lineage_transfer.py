"""Measure sensitivity to arithmetic with both simulation inputs held fixed."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from alife.analysis import lineages
from alife.experiments import rivals as x
from alife.experiments.archive import load, save
from alife.learning.segments import Segment, paired_replay


def read_step(before, step):
    group = x.b.GROUP
    record = step.records[group]
    living = step.state.groups[group]
    return torch.stack(
        (
            before.groups[group].uid,
            record.actions["intake"],
            living.uid,
            living.genes[lineages.LABEL],
        ),
        -1,
    ).long()


def summarize(trace):
    """Keep pairs together even when the sampled action changes a lineage."""
    first, second = trace
    old, commands, uid, tag = first.unbind(-1)
    active = old >= 0
    matched = active & old.eq(second[..., 0])
    action = matched & commands.ne(second[..., 1])
    mismatch = (first != second).any((-1, -2))
    first_index = mismatch.long().argmax(0) + 1
    differing = torch.where(mismatch.any(0), first_index, 0)

    def living(last):
        identities, lineage = last[-1, ..., 2:].unbind(-1)
        return torch.stack(
            [((identities >= 0) & (lineage == i)).sum(1) for i in (1, 0)], -1
        )

    return {
        "decisions": int(active.sum()),
        "same_occupant": int(matched.sum()),
        "different_commands": int(action.sum()),
        "first_disagreement": differing.tolist(),
        "source_count": living(first).tolist(),
        "copy_count": living(second).tolist(),
    }


@torch.inference_mode()
def compare(model, donors, seed, reverse, device, *, end=x.TICKS[-1], block=x.b.BLOCK):
    original = x.engine(model, "anchor", "no_export", donors, reverse)
    target = "cpu" if device == "cuda" else "cuda"
    other = deepcopy(original).to(target)
    original = original.to(device)
    state = original.start(len(donors), seed=seed)
    left = Segment(original, read_step, capture=4 if device == "cuda" else 0)
    right = Segment(other, read_step, capture=4 if target == "cuda" else 0)
    frames = []
    for (_, observed), (_, replica) in paired_replay(
        left, right, state, end, block=block
    ):
        frames.append(torch.stack((observed.cpu(), replica.cpu())))
    return summarize(torch.cat(frames, 1))


def difference(rows, key):
    records = torch.tensor([row[key] for row in rows]).double()
    return (records[..., 0] - records[..., 1]).mean().item()


def run(seed, root, source):
    provenance, donors = x.source_data(seed, "immediate", source, root)
    ground = x.FIRST_GROUND + x.SEEDS.index(seed)
    data = {"seed": seed, "origin": provenance, "ground": ground}
    for device in ("cpu", "cuda"):
        # Load from the same weights for both devices and both assignments.
        rows = [
            compare(x.b.h.read(root, "immediate", seed), donors, ground, side, device)
            for side in (False, True)
        ]
        data[device] = rows
        print(
            device,
            "decisions",
            sum(row["decisions"] for row in rows),
            "different commands",
            sum(row["different_commands"] for row in rows),
            "net",
            difference(rows, "source_count"),
            difference(rows, "copy_count"),
            flush=True,
        )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=x.SEEDS, default=x.SEEDS[0])
    p.add_argument("--out", type=Path, default=Path("runs/lineage-test/device.json"))
    p.add_argument("--root", type=Path, default=x.v.ROOT)
    p.add_argument("--source", type=Path, default=x.SOURCE)
    p.add_argument("--reproduce", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    data = run(args.seed, args.root, args.source)
    if args.reproduce:
        if load(args.out) != data:
            raise ValueError("The paired replay changed")
    else:
        save(args.out, data)
