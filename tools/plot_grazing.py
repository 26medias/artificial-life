"""Show how survival, travel geometry and shared openings differ on covered ground."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "evaluation" / "summary.json")
    fig, (left, mid, right) = panels(
        "Staying close rarely meant moving together",
        (
            "Survival out of 384 ticks",
            "Movement with a fixed census",
            "Intake on the recorded paths",
        ),
        width=16.4,
        height=5.8,
        bottom=0.255,
        left=0.092,
        space=0.36,
    )
    names = ["survival", "ground", "vision", "intake", "neutral"]
    labels = [
        "Both senses",
        "Ground only",
        "Vision only",
        "Intake search",
        "Random ranks",
    ]

    def column(name, metric):
        return np.array([r[name][metric] for r in data["fits"]])

    for j, name in enumerate(names):
        y = column(name, "alive")
        color = TEAL if j == 0 else GRAY
        left.hlines(j, 0, y.mean(), lw=2, color=color)
        left.scatter(
            y,
            np.linspace(j - 0.13, j + 0.13, len(y)),
            edgecolors=color,
            facecolors="white",
            s=23,
        )
        left.scatter(y.mean(), j, c=color, s=47, zorder=4)
        for delta, metric, shade, marker, key in [
            (-0.12, "close", BLUE, "s", "Close"),
            (0.12, "joint", ORANGE, "^", "All three conditions"),
        ]:
            dots(
                mid,
                j + delta,
                column(name, metric) * 100,
                shade,
                marker,
                label=key if not j else None,
                spread=0.075,
            )
        for delta, metric, shade, marker, key in [
            (-0.12, "intake", TEAL, "o", "Shared"),
            (0.12, "private", GRAY, "s", "Private"),
        ]:
            dots(
                right,
                j + delta,
                column(name, metric),
                shade,
                marker,
                label=key if not j else None,
                spread=0.075,
            )
    right.axhline(0.045, lw=1.1, c=GRAY, ls="--")
    left.set(
        yticks=np.arange(len(names)),
        yticklabels=labels,
        ylim=(4.5, -0.5),
        xlim=(0, 400),
        xlabel="Mean ticks alive",
    )
    left.grid(axis="y", visible=False)
    for ax in (mid, right):
        ax.set_xticks(
            np.arange(len(names)),
            ["Both", "Ground", "Vision", "Intake", "Random"],
            rotation=20,
        )
        ax.set_xlim(-0.5, 4.5)
        ax.grid(axis="x", visible=False)
    mid.set(ylim=(-5, 108), ylabel="Fraction of ticks (%)")
    right.set(ylim=(0.01, 0.064), ylabel="Gross intake per body per tick")
    handles, labels = mid.get_legend_handles_labels()
    for item, label in zip(handles, labels, strict=True):
        right.scatter(
            [],
            [],
            s=item.get_sizes(),
            marker=item.get_paths()[0],
            color=item.get_facecolors()[0],
            label=label,
        )
    finish(
        fig,
        root / "grazing.png",
        "Open circles show eight search runs. Close travel also requires aligned headings and sustained translation. The dashed line marks the cost per tick. Private openings preserve stock competition.",
        legend=right,
        columns=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/grazing"))
    plot(**vars(p.parse_args()))
