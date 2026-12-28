"""Show the contrast between dusk recall and performance across generations."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    contacts = load(root / "contacts/summary.json")
    seeds = [str(s) for s in data["seeds"][1:]]
    fig, (memory, motion, share) = panels(
        "Does learning to link sight and smell help a lineage persist?",
        (
            "Recall after one day",
            "Movement after dark",
            "Competition over eight nights",
        ),
        width=15.9,
        height=5.6,
        left=0.065,
        bottom=0.26,
        space=0.31,
    )
    for j, (part, color) in enumerate((("seen", TEAL), ("all", BLUE), ("new", ORANGE))):
        key = f"own.scene.{part}"
        points = [contacts["fits"][s]["metrics"][key] * 100 for s in seeds]
        dots(memory, j, points, color, spread=0.17)
    memory.axhline(50, color=GRAY, lw=1.2, ls=":")
    memory.set(
        xticks=range(3),
        xticklabels=["Touched", "All four", "Untouched"],
        xlabel="Materials used to test recall",
        ylabel="Correct sign of the effect (%)",
        ylim=(29, 86),
        xlim=(-0.42, 2.42),
    )
    curves = []
    for s in seeds:
        fit = data["fits"][s]["metrics"]["mixed"]
        y = np.array(
            [fit[f"night.{a}.effort_rate"][0] / 10 for a in ("second", "first")]
        )
        motion.plot([0, 1], y, color=GRAY, alpha=0.62, lw=1.3)
        for j, c in enumerate((GRAY, TEAL)):
            motion.scatter(j, y[j], s=29, edgecolor=c, facecolor="white", zorder=3)
        points = 50 * (1 + np.array(fit["advantage"]))
        curves.append(points)
        share.plot(range(5), points, color=GRAY, lw=1.15, alpha=0.57)
    for j, c in enumerate((GRAY, TEAL)):
        v = data["means"][f"mixed.night.{('second', 'first')[j]}.effort_rate"][0]
        motion.scatter(j, v / 10, color=c, s=55, zorder=4)
    motion.set(
        xlim=(-0.29, 1.29),
        xticks=[0, 1],
        xticklabels=["Without link", "Learning"],
        ylabel="Active decisions at night (%)",
        xlabel="Lineages sharing a world",
    )
    share.axhline(50, color=GRAY, lw=1.15, ls=":")
    share.plot(range(5), np.mean(curves, 0), marker="o", color=TEAL, lw=2.6, ms=6)
    share.set(
        xlim=(-0.19, 4.22),
        xticks=list(range(5)),
        xticklabels=data["ticks"],
        xlabel="Census tick (log scale)",
        ylabel="Learning lineage's share of time lived (%)",
        ylim=(43.7, 50.8),
    )
    for ax in (memory, motion, share):
        ax.grid(axis="x", visible=False)
    finish(
        fig,
        root / "daylight.png",
        "Open circles or thin lines show seven starting controllers. Solid points show means. The recall test used new lives. Censuses include extinct populations.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/daylight"))
    plot(p.parse_args().root)
