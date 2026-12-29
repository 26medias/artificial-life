"""Compare feeding probability before contact with lifespan on the same ground."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib.ticker import PercentFormatter

from tools.arms_report import OUT
from tools.figures import BLUE, GRAY, INK, MUTED, ORANGE, TEAL, finish, panels


def plot(root=OUT):
    data = json.loads((root / "summary.json").read_text())
    with (root / "networks.csv").open() as f:
        rows = [
            x
            for x in csv.DictReader(f)
            if x["development"] == "0" and x["world"] == "limited_anchor"
        ]
    labels = ("4 arms", "4 arms, double weight", "8 arms", "8 arms, half weight")
    variants = ("four", "double", "eight", "half")
    fig, axes = panels(
        "What do extra arms buy a hungry animal?",
        ("Chance of eating on the first step", "Mean steps lived out of 48"),
        left=0.177,
        right=0.96,
        width=13.6,
        height=5.85,
        bottom=0.22,
        space=0.22,
    )
    for ax, xmax, field in zip(axes, (0.76, 48), ("first", "active"), strict=True):
        for i, (v, color) in enumerate(
            zip(variants, (GRAY, ORANGE, TEAL, BLUE), strict=True)
        ):
            group = [float(r[field]) for r in rows if r["body"] == v]
            avg = data["mean"]["limited_anchor." + v][field]
            ax.barh(i, avg, height=0.51, color=color + "38")
            for j, x in enumerate(group):
                ax.scatter(
                    x,
                    i + (j - 2.5) * 0.075,
                    zorder=3,
                    s=26,
                    c="white",
                    edgecolors=color,
                    linewidths=1.3,
                )
            ax.vlines(avg, i - 0.255, i + 0.255, colors=color, lw=3, zorder=4)
            ax.text(
                xmax * 0.995,
                i,
                f"{avg:.1%}" if field == "first" else f"{avg:.2f}",
                color=INK,
                fontsize=11.5,
                weight="bold",
                ha="right",
                va="center",
            )
        ax.set_xlim(0, xmax)
        ax.grid(visible=False, axis="y")
        ax.set_ylim(3.55, -0.53)
        ax.set_yticks(range(4))
        if field == "first":
            ax.set_yticklabels(labels, fontsize=11, weight="bold", color=MUTED)
            ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_yticklabels([])
            ax.set_xticks([0, 8, 16, 24, 32, 40, 48])
    finish(
        fig,
        root / "arms.png",
        "Rooted bodies on slowly regrowing ground. Each dot represents one trained brain across 4,096 starts. The bars show means across the six follow-up brains.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    plot(parser.parse_args().root)
