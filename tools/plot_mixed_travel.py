"""Show initial frequency, contact consequences and extinction separately."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, INK, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    summary = load(root / "summary.json")
    means = summary["means"]
    reports = [summary["fits"][str(k)] for k in summary["followup"]]
    fig, (even, start, duration) = panels(
        "Can a family spread when it starts alone?",
        (
            "Seven founders on each side",
            "Starting with 1, 7 or 13",
            "Worlds still occupied",
        ),
        width=15.8,
        height=5.65,
        left=0.063,
        bottom=0.26,
        space=0.35,
    )
    even.axhline(50, color=GRAY, lw=1, ls=":")
    even.grid(axis="x", visible=False)
    pair = (
        np.asarray(
            [
                [r[s + ".adapted.share"][-1] for s in ("lethal", "harmless")]
                for r in reports
            ]
        )
        * 100
    )
    for a, b in pair:
        even.plot((0, 1), (a, b), lw=1.15, color=GRAY, alpha=0.6)
    for i, color in enumerate((ORANGE, TEAL)):
        even.scatter(
            np.full(len(pair), i),
            pair[:, i],
            facecolors="white",
            edgecolors=color,
            s=30,
            lw=1.25,
            zorder=3,
        )
    even.plot((0, 1), pair.mean(0), marker="D", color=INK, lw=2.4, zorder=4)
    even.set(
        xticks=(0, 1),
        xticklabels=("Lethal", "Harmless"),
        xlabel="Contact with hunter",
        ylabel="Ordinary share of time lived (%)",
        xlim=(-0.3, 1.3),
    )
    start.grid(axis="x", visible=False)
    start.axhline(0, color=GRAY, lw=1, ls=":")
    for i, (arm, c) in enumerate(
        (("rare", BLUE), ("adapted", TEAL), ("common", VIOLET))
    ):
        x = 100 * np.array([r["lethal." + arm + ".change"][-1] for r in reports])
        dots(start, i, x, c, spread=0.15)
    start.set(
        xticks=range(3),
        xticklabels=["1 of 14", "7 of 14", "13 of 14"],
        xlabel="Founders with ordinary vision",
        ylabel="Shift from starting share (points)",
        xlim=(-0.37, 2.37),
    )
    for key, name, c, marker in (
        ("all_ordinary", "All ordinary", TEAL, "o"),
        ("adapted", "Half ordinary", BLUE, "s"),
        ("all_adapted", "All adapted", VIOLET, "^"),
    ):
        y = 100 * np.asarray(means[f"lethal.{key}.active"])
        duration.plot(
            summary["ticks"], y, lw=2.2, label=name, color=c, marker=marker, ms=5
        )
    duration.set(
        xticks=summary["ticks"],
        xlabel="Elapsed steps",
        ylabel="Occupied worlds (%)",
        ylim=(-4, 105),
    )
    duration.legend(frameon=False, loc="lower left", fontsize=9.5)
    finish(
        fig,
        root / "mixed-travel.png",
        "Ordinary families can see peers. Adapted families were selected without that view. Symbols on the left and center show seven paired searches and their means. The last two panels use lethal contact.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/mixed-travel"))
    plot(**vars(parser.parse_args()))
