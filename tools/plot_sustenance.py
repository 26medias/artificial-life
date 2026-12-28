"""Private learning from the lower of two reserves in a continuous life."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (life, effect, fork) = panels(
        "Learning which memory keeps a body fed",
        (
            "Lower of the two reserves",
            "Learning minus uniform choice",
            "Keep minus erase the preference",
        ),
        width=17.5,
        height=6.05,
        left=0.061,
        bottom=0.225,
        space=0.43,
    )
    timeline = np.arange(1, 9) * 96
    variants = (
        ("learn", "Learn", TEAL, "o"),
        ("uniform", "Uniform choice", GRAY, "s"),
        ("reverse", "Reverse feedback", ORANGE, "v"),
        ("arrival", "Arrival only", BLUE, "^"),
    )
    for name, title, color, marker in variants:
        y = np.asarray(data["estimates"]["all." + name + ".reserve"]["mean"]) * 100
        life.plot(
            timeline,
            y,
            color=color,
            marker=marker,
            label=title,
            linewidth=1.7,
            markersize=5,
        )
    life.set(
        xticks=timeline,
        ylabel="Mean remaining capacity (%)",
        xlabel="End of 96-move interval",
    )
    life.axvline(384, ls="--", color=GRAY, lw=1)
    labels = ("All", "Plane", "Volume", "Network", "Distinct", "Twelve", "Four")
    keys = ("all", "plane", "volume", "network", "distinct", "intermediate", "repeated")
    for ax in (effect, fork):
        ax.set(ylim=(-0.65, 6.65))
        ax.set_yticks(range(6, -1, -1), labels)
        ax.axvline(0, color=GRAY, lw=1.15)
        for y in (2.5, 5.5):
            ax.axhline(y, color=GRAY, lw=0.6)
    for i, key in enumerate(keys):
        paired_row(
            effect, data, key + ".learn-uniform.late_reserve", 6 - i, TEAL, scale=100
        )
        paired_row(fork, data, key + ".keep-erase.reserve", 6 - i, TEAL, scale=100)
    effect.set_xlabel("Moves 385–768 (percentage points)")
    fork.set_xlabel("Moves 673–768 (percentage points)")
    finish(
        fig,
        root / "sustenance.png",
        "Both late copies stop preference learning after move 576. Only one keeps its learned weights. Open circles show 12 fits. Filled dots and lines show means and paired 95% intervals.",
        legend=life,
        columns=4,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/sustenance"))
    plot(parser.parse_args().root)
