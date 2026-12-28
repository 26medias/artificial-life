"""Disentangle acquiring evidence by moving and interpreting each contact."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, INK, ORANGE, TEAL, dots, finish, panels


def plot(root):
    raw = load(root / "summary.json")
    data = raw["main"]
    fits = raw["fits"][1:]
    modes = ["leaky", "direct", "constant"]
    labels = ["Gradual", "Immediate", "Fixed"]
    fig, (left, mid, right) = panels(
        "The history an organism collects can change what it learns",
        (
            "Contacts after a change",
            "Forecast error on replay",
            "Gradual memory versus immediate",
        ),
        width=15.9,
        height=5.6,
        left=0.056,
        space=0.41,
        bottom=0.27,
    )
    colors = (TEAL, ORANGE, BLUE)
    for j, (mode, color) in enumerate(zip(modes, colors, strict=True)):
        key = f"{mode}.mean.changed."
        for name, sign, shape in (("gain", 1, "o"), ("harm", -1, "s")):
            values = [sign * r[key + name] for r in fits]
            dots(left, j, values, color, shape, spread=0.13)
    left.axhline(0, lw=1, color=GRAY)
    left.set(
        xticks=range(3),
        xticklabels=labels,
        xlim=(-0.5, 2.5),
        ylabel="Gains above zero, injuries below",
        xlabel="Memory in the moving body",
    )
    left.grid(axis="x", visible=False)
    grid = np.array(
        [[data["means"][f"{a}.mean.changed.{b}"] for b in modes] for a in modes]
    )
    mid.grid(visible=False)
    mid.imshow(
        grid,
        cmap=LinearSegmentedColormap.from_list(
            "loss", ["#8fcfc6", "#fbfcfc", "#f8c3a4"]
        ),
    )
    for (i, j), value in np.ndenumerate(grid):
        mid.text(
            j,
            i,
            f"{value:.3f}",
            ha="center",
            va="center",
            color=INK,
            size=13,
            weight="bold" if i == j else "normal",
        )
    mid.set(
        xticks=range(3),
        yticks=range(3),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Who gathered the evidence?",
        xlabel="Which memory read it?",
    )
    for spine in mid.spines.values():
        spine.set_visible(False)
    mid.set_aspect("auto")
    for j, (metric, color) in enumerate(
        zip(("collection", "interpretation", "own"), colors, strict=True)
    ):
        values = [r[f"mean.changed.{metric}"] for r in fits]
        dots(right, j, values, color, spread=0.14)
    right.set(
        xticks=range(3),
        xticklabels=["Collect", "Interpret", "Total"],
        xlim=(-0.5, 2.5),
        xlabel="Contributions to the total difference",
        ylabel="Decrease in log loss",
    )
    right.grid(axis="x", visible=False)
    right.axhline(0, color=GRAY, lw=1)
    finish(
        fig,
        root / "sampling.png",
        "Open circles are follow-up fits. All nine cells use the same queries. Lower loss is better in the middle panel. Positive differences on the right favor gradual memory.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/sampling"))
    plot(**vars(p.parse_args()))
