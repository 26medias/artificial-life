"""Probability of trying an alternative across matched physical futures."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from alife.experiments.first_use import CASES
from tools.figures import GRAY, ORANGE, TEAL, finish, panels


def plot(root):
    result = load(root / "summary.json")
    means = result["means"]
    check, horizon = result["endpoints"]
    fig, axes = panels(
        "When does a body try an alternative?",
        (
            "The usable nutrient changes",
            "Scraping stops exposing food",
            "Scraping starts exposing food",
        ),
        width=16.9,
        height=6.1,
        left=0.059,
        bottom=0.231,
        space=0.17,
    )
    for ax, case in zip(axes, CASES, strict=True):
        ax.axvline(check, color=GRAY, lw=1, ls=":")
        for key, label, color, style in (
            ("pool.change", "Pools, change", TEAL, "-"),
            ("pool.same", "Pools, unchanged", TEAL, "--"),
            ("direct.change", "Direct, change", ORANGE, "-"),
            ("direct.same", "Direct, unchanged", ORANGE, "--"),
        ):
            values = 100 * np.array(means[case + "." + key])
            x = np.arange(1, len(values) + 1)
            solid = style == "-"
            ax.plot(
                x,
                values,
                color=color,
                lw=2.5 if solid else 1.8,
                ls=style,
                label=label,
                marker="o" if solid else "s",
                markeredgewidth=1.35,
                ms=5 if solid else 3,
                markerfacecolor=color if solid else "white",
                markevery=[0, 1, 2, 3, 5, check - 1, 23, horizon - 1],
            )
        ax.set_xscale("log")
        ax.set_xticks(
            [1, 2, 3, 6, check, 24, horizon],
            ["1", "2", "3", "6", str(check), "24", str(horizon)],
        )
        ax.minorticks_off()
        ax.set(
            xlim=(0.96, horizon * 1.05),
            ylim=(-3.5, 104),
            yticks=range(0, 101, 20),
            xlabel="Decisions since checkpoint",
        )
    axes[0].set_ylabel("Chance of trying another option by now (%)")
    finish(
        fig,
        root / "departure.png",
        "Seven follow-up fits, 256 histories each. The direct rule sees the pool rule’s past actions and meals. In the right panel the changed and unchanged curves almost coincide for each rule.",
        legend=axes[0],
        columns=4,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/departure"))
    plot(parser.parse_args().root)
