"""Track a body's prediction and retention after a change in consequences."""

import argparse
from pathlib import Path

import torch

from alife.experiments.revision import (
    CHANGES,
    LAWS,
    MODES,
    SEEDS,
    experience,
    read,
    rollout,
)


@torch.inference_mode()
def example(
    *, mode="leaky", law="material", change="reverse", seed=155201, fit=SEEDS[0]
):
    model = read(Path("results/revision/policies"), fit, mode)
    stream = experience(seed, 0, 1, law=law, change=change, when=12)
    output = rollout(model, stream, details=True)
    print(f"Starting cue {law}    world {seed}    memory {mode}")
    print("           Before touch      After observing feedback")
    print("Contact    P(gain)    Outcome    Keep records    Keep scores")
    for t in range(24):
        if t == 12:
            print(f"----- {change} -----")
        gain = stream.outcomes[0, t, 0].bool().item()
        p = output["assigned"][0, t].item()
        observed = "gain" if gain else "injury"
        kept, scores = output["retention"][0, t].tolist()
        print(
            f"{t + 1:5d}       {(p if gain else 1 - p):.3f}    {observed:>7s}       {kept:.3f}           {scores:.3f}"
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="leaky")
    parser.add_argument("--law", choices=LAWS, default="material")
    parser.add_argument("--change", choices=CHANGES, default="reverse")
    parser.add_argument("--seed", type=int, default=155201)
    parser.add_argument("--fit", type=int, choices=SEEDS, default=SEEDS[0])
    torch.set_num_threads(2)
    example(**vars(parser.parse_args()))
