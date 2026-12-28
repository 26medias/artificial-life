"""See one pair of lives reach different predictions about the same surface."""

from pathlib import Path

import torch

from alife.experiments.evaluate_evidence import (
    Assay,
    Ordered,
    acquire,
    questions,
    swap_scores,
)
from alife.experiments.evidence import SEEDS, TASK, read


@torch.inference_mode()
def example(root=Path("results/evidence/policies"), fit=SEEDS[0]):
    model = read(root, "adaptive", fit)
    pair = Ordered(1, "cpu", "original", False, receptor=TASK, seed=Assay.conflict_seed)
    x, _ = questions(pair, "positive")
    state = acquire(pair, model, "positive")
    # Both individuals first experienced a gain from fast A.
    # They now see A moving slowly, the first of four matched questions.
    assert torch.equal(x[0], x[1])
    print("Probability of gain from slow A")
    table = {}
    for name, memory, fixed in (
        ("Own evidence", state, False),
        ("Equal weights", state, True),
        ("Exchange scores", swap_scores(state), False),
    ):
        probabilities, _ = model(x, memory, fixed=fixed)
        values = probabilities[:, 0, 0, 0].tolist()
        table[name] = values
        print(f"{name:17s}   appearance {values[0]:.3f}    speed {values[1]:.3f}")
    return table


if __name__ == "__main__":
    example()
