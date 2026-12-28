"""Separate population change, control conditions and direct lineage effects."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.figures import GRAY, ORANGE, TEAL, dots, finish, panels

LAWS = (
    ("stable", "Stable effects", TEAL, "o"),
    ("random", "Random effects", ORANGE, "D"),
)
MODES = ("inherited", "redrawn", "free", "blocked")


def plot(data, path):
    fig, (a, b, c) = panels(
        "When is memory worth its cost?",
        (
            "Inherited capacity",
            "Final capacity by condition",
            "Focal lineage after 200 ticks",
        ),
        space=0.32,
    )
    a.axhline(4, ls="--", lw=0.95, c=GRAY)
    b.axhline(4, ls="--", lw=0.95, c=GRAY)
    for j, (key, label, color, marker) in enumerate(LAWS):

        def series(mode, law=key):
            return [
                r for r in data["populations"] if r["law"] == law and r["mode"] == mode
            ]

        primary = series("inherited")
        ticks = [r["tick"] for r in primary[0]["history"]]
        curves = np.array([[r["capacity"] for r in s["history"]] for s in primary])
        for y in curves:
            a.plot(ticks, y, c=color, lw=0.85, alpha=0.32)
        a.plot(
            ticks,
            curves.mean(0),
            c=color,
            lw=2.3,
            label=label,
            marker=marker,
            markevery=5,
            markersize=4,
        )
        for i, mode in enumerate(MODES):
            values = [s["capacity"]["mean"] for s in series(mode)]
            dots(b, i + 0.21 * (j - 0.5), values, color, marker, spread=0.062)
        samples = np.array(
            [
                [d["lineage"]["mean"] for d in r["dose"]]
                for r in data["gardens"]
                if r["law"] == key
            ]
        )
        for y in samples:
            c.plot(range(9), y, c=color, alpha=0.33, lw=0.8)
        c.plot(range(9), samples.mean(0), c=color, lw=2.3, marker=marker, markersize=5)
    a.set(
        xlabel="Simulation tick",
        ylabel="Entries per living individual",
        xticks=[0, 700, 1400, 2100],
    )
    b.set(
        xticks=range(4),
        xticklabels=["Paid", "Random\nat birth", "Free", "Recall\nblocked"],
        xlim=(-0.45, 3.45),
        ylabel="Mean entries at tick 2,100",
    )
    c.set(
        xticks=range(9),
        xlabel="Focal founder’s capacity",
        ylabel="Living lineage members",
    )
    b.tick_params(axis="x", labelsize=9)
    for ax in (a, b, c):
        ax.margins(y=0.11)
    finish(
        fig,
        path,
        "Thin lines and open symbols show individual fits. Heavy lines and filled symbols show means. Capacity is conditional on survival. Lineage counts include zeros.",
        legend=a,
        columns=2,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/capacity"))
    a = p.parse_args()
    plot(json.loads((a.root / "summary.json").read_text()), a.root / "selection.png")
