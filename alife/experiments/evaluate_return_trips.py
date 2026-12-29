"""Keep the same meal and initial body through each terrain or memory intervention."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import torch

from alife.experiments import return_trips as tr
from alife.experiments.archive import load, save

TEST = (256, 362101)
LENGTH = 12
SWAPS = {
    "same": (),
    "once": (5,),
    "false_meal": (5,),
    "erase": (5,),
    "three": (3, 6, 9),
}


def changes(n, kind):
    """Trip numbers count from one. Change just before the listed walks."""
    schedule = torch.zeros(LENGTH, 2 * n, dtype=torch.bool)
    for i in SWAPS[kind]:
        schedule[i - 1 :] = ~schedule[i - 1 :]
    return schedule


def run(base, circuits, kind):
    """Get one arrival per trip, paired clearing and trained circuit."""
    n = len(base["start"]) // 2
    return tr.series(
        base,
        circuits,
        changes(n, kind),
        tr.DEFAULT.steps,
        false_meal=5 if kind == "false_meal" else None,
        erase=kind == "erase",
    )


def check_timing(samples):
    once = samples["once"]
    n = once.shape[1] // 2
    # The head start in all five conditions has the same zero memory.
    if any(not torch.equal(x[0], once[0]) for x in samples.values()):
        raise ValueError("Intervention affected the first trip")
    for name, end in (("three", 2), ("same", 4), ("false_meal", 5)):
        if not torch.equal(samples[name][:end], once[:end]):
            raise ValueError("Intervention leaked into the shared history")
    erased = samples["erase"]
    if any(not torch.equal(x, once[0]) for x in erased[:4]) or any(
        not torch.equal(x, once[0].roll(n, 0)) for x in erased[4:]
    ):
        raise ValueError("Clearing all private state failed to recover a fresh trip")


def table(times):
    """Pack in trip order, then all lower-short and all upper-short starts."""
    return base64.b64encode(times.byte().contiguous().numpy().tobytes()).decode("ascii")


def evaluate(root=tr.ROOT, *, check=False, seeds=tr.PILOTS + tr.SEEDS):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct seeds")
    names, weights = [], []
    for number in seeds:
        histories = []
        for trained in tr.HISTORY:
            rec = load(tr.path(root, number, trained))
            histories.append(tr.validate(rec, number, trained))
            names.append(f"{trained}-{number}")
            weights.append(rec["weights"])
        prefix = tr.DEFAULT.warm * tr.DEFAULT.groups
        if histories[0][:prefix] != histories[1][:prefix]:
            raise ValueError(
                "Matched training diverged before the first possible exchange"
            )
    weights = torch.tensor(weights, dtype=torch.float64)
    base = tr.pair(*TEST)
    print(
        "Shared first",
        tr.DEFAULT.warm,
        "rounds checked for",
        len(seeds),
        "pairs",
        flush=True,
    )
    result = {
        "version": 1,
        "test": list(TEST),
        "trips": LENGTH,
        "field": {k: v.tolist() for k, v in base.items()},
        "switches": {k: list(v) for k, v in SWAPS.items()},
        "times": {},
    }
    samples = {}
    for key in SWAPS:
        times = run(base, weights, key)
        samples[key] = times
        print(key, times.numel(), "trips", int((times > 0).sum()), "meals", flush=True)
    check_timing(samples)
    for i, name in enumerate(names):
        result["times"][name] = {k: table(x[..., i]) for k, x in samples.items()}
    target = root / "trials.json.gz"
    if check:
        if load(target) != result:
            raise ValueError("Evaluation differs from the archive")
    else:
        save(target, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/return-trips"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        evaluate(a.root, check=a.check)
