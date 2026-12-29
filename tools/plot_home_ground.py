"""Separate how well a family does at home from the cost of a reversal."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, TEAL, finish, paired_row, panels


def plot(root, repeat):
    runs = [
        (load(p / "summary.json"), label, col, mark, offset)
        for p, label, col, mark, offset in (
            (root, "Original worlds", TEAL, "o", 0.17),
            (repeat, "New worlds", BLUE, "^", -0.17),
        )
    ]
    fig, (share, change) = panels(
        "Does a family lose ground when a familiar meal becomes harmful?",
        (
            "A. Family share against copies with zeroed connections",
            "B. Advantage at home over reversed ground",
        ),
        width=15.8,
        height=5.9,
        left=0.091,
        space=0.47,
        bottom=0.24,
    )
    for data, label, col, mark, offset in runs:
        for i, key in enumerate(("unfamiliar", "reversed", "home")):
            paired_row(
                share,
                data,
                "stable.zero." + key + ".conditional",
                i + offset,
                col,
                scale=100,
                spread=0.108,
                marker=mark,
                label=label if i == 0 else None,
            )
        for i, key in enumerate(("stable-random", "random", "stable")):
            paired_row(
                change,
                data,
                key + ".zero.home-reversed.share",
                i + offset,
                col,
                scale=100,
                spread=0.108,
                marker=mark,
            )
    share.set(
        yticks=(0, 1, 2),
        yticklabels=("New colors", "Effects reversed", "Home"),
        xlabel="Family share in contests with founders (%)",
        ylim=(-0.48, 2.48),
    )
    change.set(
        yticks=(0, 1, 2),
        yticklabels=("Difference", "Random effects", "Stable effects"),
        xlabel="Home minus reversed, all sources (percentage points)",
        ylim=(-0.48, 2.48),
    )
    for ax, zero in ((share, 50), (change, 0)):
        lower, upper = ax.get_xlim()
        ax.set_xlim(min(lower, zero - 1), max(upper, zero + 1))
        ax.axvline(zero, color=GRAY, lw=1.4, zorder=2)
    finish(
        fig,
        root / "home-ground.png",
        "Each small circle is a trained brain. Large symbols show means. Lines show 95% resampling intervals. The same seven brains appear in both sets of worlds.",
        legend=share,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/home-ground"))
    parser.add_argument(
        "--repeat", type=Path, default=Path("results/home-ground-repeat")
    )
    plot(**vars(parser.parse_args()))
