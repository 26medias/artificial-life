"""Compare the same twelve starting points trained on fixed or repeated supplies."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, PALE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "evaluation" / "summary.json")
    fig, (same, transfer, control) = panels(
        "What changes when each nutrient comes from a single place?",
        (
            "Fixed test plane, all fits",
            "Late reserve across test worlds",
            "Find both, then keep feeding",
        ),
        width=18.5,
        height=6.1,
        left=0.06,
        bottom=0.22,
        space=0.47,
    )
    fits = data["fits"]
    n = len(data["seeds"])
    x = np.arange(1, n + 1)
    same.axvspan(0.5, len(data["development"]) + 0.5, color=PALE, alpha=0.75)
    methods = (
        ("fixed", "Fixed training", TEAL, "o"),
        ("repeated", "Repeated training", ORANGE, "s"),
    )
    rows = [
        ("plane.nearest", "Fixed 2D"),
        ("volume.nearest", "Fixed 3D"),
        ("plane.repeated", "Repeated 2D"),
        ("volume.repeated", "Repeated 3D"),
    ]
    ys = []
    for off, (method, label, color, marker) in zip((0.19, -0.19), methods, strict=True):
        y = 100 * np.array(fits[f"plane.{method}.nearest.intact.late_reserve"])[:, 0]
        ys.append(y)
        same.scatter(x, y, s=34, marker=marker, label=label, color=color, zorder=4)
        for j, (key, _) in enumerate(reversed(rows)):
            body, ground = key.split(".")
            paired_row(
                transfer,
                data,
                f"{body}.{method}.{ground}.intact.late_reserve",
                j + off,
                color,
                scale=100,
                marker=marker,
                spread=0.13,
            )
    same.vlines(x, *ys, color=GRAY, lw=1.1)
    same.set(
        xticks=x,
        xlim=(0.5, n + 0.5),
        ylim=(-2, 60),
        xlabel="Initialization in seed order · first shaded",
        ylabel="Lower store (% of capacity)",
    )
    transfer.set(
        yticks=range(4),
        yticklabels=[x for _, x in reversed(rows)],
        ylim=(-0.5, 3.5),
        xlim=(-2, 74),
        xlabel="Lower store (% of capacity)",
    )
    tests = [
        ("intact", "Intact"),
        ("erase", "Erase direction"),
        ("reverse", "Reverse it"),
        ("uniform", "Move randomly"),
    ]
    for j, (arm, _) in enumerate(reversed(tests)):
        for off, name, label, color, marker in (
            (0.19, "found", "Ever found both", BLUE, "^"),
            (-0.19, "late_supplied", "Time with both positive", TEAL, "o"),
        ):
            paired_row(
                control,
                data,
                f"plane.fixed.nearest.{arm}.{name}",
                j + off,
                color,
                scale=100,
                marker=marker,
                spread=0.13,
                label=label if j == 0 else None,
            )
    control.set(
        yticks=range(4),
        yticklabels=[x for _, x in reversed(tests)],
        ylim=(-0.5, 3.5),
        xlim=(-3, 98),
        xlabel="Fixed training and test on the plane (%)",
    )
    control.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        columnspacing=0.8,
        fontsize=9.5,
        handletextpad=0.3,
    )
    finish(
        fig,
        root / "homing.png",
        "96 lives per condition and fit  ·  Late measures use moves 385–768. Center and right show all 11 follow-ups, their means and pointwise 95% intervals.",
        legend=same,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/homing"))
    plot(parser.parse_args().root)
