"""Let two bodies choose a viewpoint before revealing what the skin will measure."""

import argparse
from pathlib import Path

import torch

from alife.experiments import aperture as f
from alife.experiments.evaluate_aperture import MAIN, evaluate_options, odds
from alife.habitats.aperture import paired_range
from alife.habitats.optics import camera, skin


@torch.inference_mode()
def compare(root, worlds=4, seed=160231, price=MAIN):
    pair = paired_range(f.CAMERA, worlds, seed)
    history = camera(f.CAMERA, pair[0])
    if not torch.equal(history, camera(f.CAMERA, pair[1])):
        raise ValueError("Expected identical initial views")
    for mode in f.MODES:
        _, model, policy = f.read(root, mode, f.SEEDS[0])
        value = evaluate_options(model, policy, history)
        choice = policy.choose(value, price)
        prior = odds(model, f.before(history)).sigmoid()
        # Actions are fixed before accessing either scene at the new position.
        result = [odds(model, f.expose(s, history, choice)).sigmoid() for s in pair]
        print(mode)
        for i, act in enumerate(choice.tolist()):
            where = "stay" if not act else f"{(act - 1) * 360 / f.EYE.choices:.0f}°"
            print(
                f"  Pair {i + 1}    {where:>5}   before {prior[i]:6.1%}    "
                f"after A {result[0][i]:6.1%}    after B {result[1][i]:6.1%}"
            )
    for label, scene in zip("AB", pair, strict=True):
        tactile = skin(f.CAMERA, scene)[0]
        print(f"Contacts in {label}    {tactile.gt(0).sum().item()} of {worlds}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/aperture/policies"))
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--seed", type=int, default=160231)
    p.add_argument("--price", type=float, default=MAIN)
    torch.set_num_threads(2)
    compare(**vars(p.parse_args()))
