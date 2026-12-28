"""Compare visible residents and independent bodies across every starting actor."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels


def paired(ax, data, labels, feature, *, scale=1):
    starts = data["starts"][1:]
    x = np.arange(len(labels))
    series = (
        np.array(
            [
                [data["fits"][str(s)][k]["metrics"][feature] for k in labels]
                for s in starts
            ]
        )
        * scale
    )
    for y in series:
        ax.plot(x, y, color=GRAY, lw=1.05, alpha=0.46)
    for j, (name, c) in enumerate(zip(labels, (TEAL, BLUE, ORANGE), strict=True)):
        interval = data["main"]["estimates"][name][feature]["percentiles"]
        ax.scatter(
            np.full(len(starts), j),
            series[:, j],
            s=28,
            linewidth=1.25,
            edgecolors=c,
            facecolors="white",
            zorder=3,
        )
        ax.vlines(j + 0.09, *(np.asarray(interval) * scale), color=c, lw=3.6, zorder=4)
        ax.scatter(j + 0.09, series[:, j].mean(), s=55, color=c, zorder=5)
    ax.grid(axis="x", visible=False)
    ax.set(xticks=x, xticklabels=list(labels.values()), xlim=(-0.32, len(labels) - 0.6))


def plot(root):
    scene = load(root / "summary.json")
    solo = load(root / "overlays/summary.json")
    fig, (heading, trio, control) = panels(
        "Can shared resources produce the appearance of flocking?",
        (
            "Moving neighbors",
            "Sustained travel by three adults",
            "Bodies that lived alone",
        ),
        width=15.9,
        height=5.65,
        left=0.065,
        space=0.32,
        bottom=0.251,
    )
    conditions = {"visible": "Visible", "dark": "Dark", "transparent": "Transparent"}
    paired(heading, scene, conditions, "excess")
    paired(trio, scene, conditions, "trio_worlds", scale=100)
    paired(
        control,
        solo,
        {"common": "Common", "mixed": "Mixed effects", "independent": "Independent"},
        "excess",
    )
    for ax in (heading, control):
        ax.axhline(0, color=GRAY, lw=1, ls=":")
        ax.set(
            ylim=(-0.03, 0.415),
            yticks=[0, 0.1, 0.2, 0.3, 0.4],
            ylabel="Local alignment above chance",
        )
    for ax in (heading, trio):
        ax.set_xlabel("Appearance of other residents")
    trio.set(
        ylim=(-3, 68),
        yticks=[0, 15, 30, 45, 60],
        ylabel="Worlds with a traveling trio (%)",
    )
    control.set_xlabel("Material schedules across isolated lives")
    finish(
        fig,
        root / "neighbors.png",
        "Each line connects one of seven controllers. Solid points show means with 95% intervals. In the right panel, every condition uses the same recorded paths.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/neighbors"))
    plot(p.parse_args().root)
