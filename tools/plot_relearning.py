"""Measure how well updates to private evidence transfer to moving bodies."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    s = load(root / "summary.json")
    fits = s["fits"]
    fig, (left, mid, right) = panels(
        "Recovery after the world changes",
        ("Net gain per 48 ticks", "Error on common queries", "Whole second half"),
        width=16.1,
        height=5.65,
        left=0.061,
        bottom=0.28,
        space=0.35,
    )
    colors = {"leaky": TEAL, "direct": ORANGE, "constant": BLUE, "full": GRAY}
    names = {
        "leaky": "Gradual",
        "direct": "Immediate",
        "constant": "Fixed",
        "full": "Keep all",
        "tied": "One rate",
        "surprise": "Surprise",
    }
    shapes = ("o", "s", "D", "^")
    for ax, key in ((left, "net"), (mid, "loss")):
        for (mode, color), shape in zip(colors.items(), shapes, strict=True):
            y = np.array(fits[f"{mode}.mean.changed.{key}"])[:, 1:]
            x = np.arange(1, 5) * 48
            ax.plot(x, y.mean(0), c=color, lw=2, marker=shape, ms=5, label=names[mode])
        ax.set(xlim=(38, 202), xticks=x, xlabel="Ticks since the change")
    left.axhline(0, lw=0.9, color=GRAY)
    left.set_ylabel("Gains minus injuries and effort")
    mid.set_ylabel("Log loss, lower is better")
    mid.axhline(np.log(2), lw=0.9, color=GRAY, ls=":")
    right.axhline(0, color=GRAY, lw=1)
    right.grid(axis="x", visible=False)
    order = ("full", "leaky", "direct", "tied", "constant", "surprise")
    for j, mode in enumerate(order):
        values = np.array(fits[f"{mode}.mean.changed.net"])[:, 0]
        dots(right, j, values, colors.get(mode, GRAY), spread=0.18)
    right.set(
        xticks=range(6),
        xticklabels=[names[k] for k in order],
        ylabel="Net gain in 192 ticks",
    )
    right.tick_params(axis="x", labelrotation=26)
    finish(
        fig,
        root / "relearning.png",
        "Each condition averages reversals and changes of predictive cue. Dotted line shows an even forecast. Open circles on the right mark individual fits. Filled circles give means.",
        legend=left,
        columns=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/relearning"))
    plot(**vars(p.parse_args()))
