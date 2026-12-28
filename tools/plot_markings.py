"""Responses to matching physical signals and their consequences in free lives."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")["populations"]
    fig, (a, b, c) = panels(
        "What did each neighbor's appearance predict?",
        (
            "One marking at a time",
            "Net energy in the next 64 ticks",
            "Survival with limited reserves",
        ),
        height=5.64,
        width=15.5,
        bottom=0.302,
        left=0.062,
        space=0.33,
    )
    a.axhline(0, lw=1, color=GRAY)
    b.axhline(0, lw=1, color=GRAY)
    for group, key in enumerate(("fixed", "learning")):
        rows = data[key]["fits"]
        for i, (probe, title, color) in enumerate(
            (("gain", "Last gain", TEAL), ("loss", "Last loss", ORANGE))
        ):
            points = np.array([r["probe"][probe] for r in rows])
            dots(
                a,
                group + (i - 0.5) * 0.31,
                points,
                color,
                label=title if not group else None,
            )
        for i, (swap, title, color, marker) in enumerate(
            (
                ("intact", "Unchanged", TEAL, "o"),
                ("matched", "Swap B", BLUE, "s"),
                ("opposite", "Swap A", VIOLET, "D"),
            )
        ):
            x = group + (i - 1) * 0.20
            energy = [r["branches"]["full_" + swap]["net"][0] * 1000 for r in rows]
            survival = [r["branches"]["scarce_" + swap]["survival"] * 100 for r in rows]
            dots(b, x, energy, color, marker, label=title if not group else None)
            dots(c, x, survival, color, marker)
    for panel in (a, b, c):
        panel.set(
            xticks=[0, 1],
            xticklabels=["Fixed neighbors", "Learning neighbors"],
            xlim=(-0.47, 1.47),
        )
    for panel, n in ((a, 2), (b, 3)):
        panel.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.154),
            ncol=n,
            frameon=False,
            fontsize=9.5,
            handletextpad=0.15,
            columnspacing=0.96,
        )
    a.set(ylabel="Expected movement toward surface", ylim=(-1.07, 1.08))
    b.set(ylabel="Net per tick × 1,000")
    c.set(ylim=(-2, 102), ylabel="Alive after 256 decisions (%)")
    c.text(
        0.50,
        -0.204,
        "Same swaps as center panel",
        ha="center",
        color=GRAY,
        transform=c.transAxes,
        fontsize=9.6,
    )
    finish(
        fig,
        root / "markings.png",
        "Swap A exchanges markings across opposite pump directions in the fixed group. Swap B preserves direction. The same permutations apply to learning neighbors. Open dots show five fits. Solid marks show means.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/markings"))
    plot(p.parse_args().root)
