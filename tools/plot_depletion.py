"""The same memory under different supply rates, bodies and time horizons."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from alife.experiments.depletion import FLOWS
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels


def plot(root):
    fig, (early, late, deaths) = panels(
        "The cost of returning to a safe place",
        ("48 decisions", "192 decisions", "Starved on a harmless meal"),
        width=16.8,
        height=5.85,
        left=0.059,
        bottom=0.26,
        space=0.33,
    )
    first = load(root / "summary.json")["estimates"]
    extended = load(root / "extended" / "summary.json")["estimates"]
    rows = (
        ("still.anchor", ORANGE, "Anchored"),
        ("still.stride", BLUE, "Moving"),
        ("flow.anchor", TEAL, "Anchored, food moves"),
    )
    for ax, scores in ((early, first), (late, extended), (deaths, extended)):
        ax.axvline(40, ls=":", lw=1.2, color=GRAY)
        ax.set(
            xlim=(9.5, 102.5),
            xticks=[12.5, 25, 40, 50, 75, 100],
            xticklabels=["12.5", "25", "40", "50", "75", "100"],
            xlabel="Missing food restored each step (%)",
        )
        if ax is deaths:
            ax.set(ylabel="Share of starting bodies at 192 steps (%)")
        else:
            ax.set(ylabel="Steps alive with recall minus without")
            ax.axhline(0, ls="--", lw=1, color=GRAY)
        for prefix, color, label in rows:
            rate = np.array(FLOWS[prefix.split(".")[0]]) * 100
            suffix = "intact.cell_death" if ax is deaths else "recall.lifetime"
            item = scores[f"{prefix}.{suffix}"]
            scale = 100 if ax is deaths else 1
            y = scale * np.array(item["mean"])
            lo, hi = (scale * np.array(item["percentiles"])).T
            if prefix.startswith("flow"):
                ax.vlines(rate, lo, hi, color=color, lw=1.5, zorder=6)
                ax.scatter(
                    rate, y, marker="D", s=37, label=label, color=color, zorder=7
                )
            else:
                ax.plot(
                    rate,
                    y,
                    lw=1.65,
                    color=color,
                    marker="o",
                    markersize=4.6,
                    label=label,
                    zorder=4,
                )
                ax.fill_between(rate, lo, hi, color=color, alpha=0.13, lw=0)
    finish(
        fig,
        root / "depletion.png",
        "Dotted line at maintenance on one cell. Bands and whiskers show pointwise 95% intervals. At right, starvation ends at least four consecutive harmless meals from one cell with recall available.",
        legend=early,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/depletion"))
    plot(parser.parse_args().root)
