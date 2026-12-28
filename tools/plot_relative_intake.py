"""The cost of giving up an absolute scale and its return after sensor changes."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels

RULES = (
    ("raw", "Raw reading", GRAY),
    ("early", "First eight", ORANGE),
    ("recent", "Running average", TEAL),
)


def plot(root):
    fig, (moving, still, comparison) = panels(
        "How large was the last meal?",
        (
            "New use for a moving body",
            "New yield for a filter",
            "Running average minus first eight",
        ),
        width=16.8,
        height=5.95,
        left=0.056,
        bottom=0.26,
        space=0.35,
    )
    for index, (folder, metric, ax, label) in enumerate(
        (
            ("mobile", "start.future", moving, "Moving"),
            ("filter", "midpoint.future", still, "Filter"),
        )
    ):
        study = load(root / folder / "summary.json")
        e = study["estimates"]
        for j, (code, title, color) in enumerate(RULES):
            vals = [e[code + op + "." + metric] for op in ("", "_down", "_up")]
            means = np.array([v["mean"][0] for v in vals])
            limits = np.array([v["percentiles"][0] for v in vals]).T
            x = np.arange(3) + 0.22 * (j - 1)
            ax.bar(x, means, color=color, width=0.205, label=title, zorder=3)
            ax.errorbar(
                x,
                means,
                yerr=np.abs(limits - means),
                color="#183f44",
                fmt="none",
                lw=1.3,
                capsize=3,
                zorder=4,
            )
        ax.set(
            ylim=(0, 96 if index == 0 else 74),
            xticks=[0, 1, 2],
            xticklabels=["Unchanged", "Quartered", "Quadrupled"],
            xlabel="Sensor gain after choice 32",
            ylabel="Food in the last 32 choices",
        )
        ax.grid(axis="x", visible=False)
        for y, suffix in enumerate(("_shift", "", "_change")):
            key = "recent-early" + suffix + "." + metric
            item = e[key]
            offset = 2 - y + (0.14 if index == 0 else -0.14)
            color = BLUE if index == 0 else VIOLET
            mean = item["mean"][0]
            comparison.plot(item["percentiles"][0], [offset] * 2, color=color, lw=1.8)
            comparison.scatter(
                mean,
                offset,
                color=color,
                s=46 if index == 0 else 41,
                marker="o" if index == 0 else "s",
                label=label if y == 0 else None,
                zorder=5,
            )
    comparison.axvline(0, color=GRAY, ls=":", lw=1.2)
    comparison.set(
        ylim=(-0.8, 2.5),
        yticks=[2, 1, 0],
        yticklabels=["Changed", "Unchanged", "Difference"],
        xlabel="Food gained within each body",
        xlim=(-7, 16),
    )
    comparison.grid(axis="y", visible=False)
    comparison.legend(loc="lower right", frameon=False, ncol=2, fontsize=9.4)
    finish(
        fig,
        root / "relative-intake.png",
        "Gain changes coincide with a real opportunity. The right panel averages the two changes and subtracts the unchanged gap on the bottom row. Intervals resample 64 populations.",
        legend=moving,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/relative-intake"))
    plot(**vars(parser.parse_args()))
