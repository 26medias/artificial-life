"""Separate changes to steering from the effect of different groupmates."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import GRAY, ORANGE, TEAL, finish, panels


def plot(root):
    s = load(root / "summary.json")
    fig, (travel, survival, differences) = panels(
        "What changed inside a family?",
        (
            "Close travel without a hunter",
            "Time alive with a hunter",
            "Mixing the same relatives",
        ),
        width=16.4,
        height=5.8,
        left=0.059,
        bottom=0.255,
        space=0.36,
    )
    seeds = s["seeds"][1:]

    def vector(arm, label, key):
        return np.array(
            [s["fits"][str(i)][arm]["values"][label + "." + key] for i in seeds]
        )

    for ax, key, label, factor in (
        (travel, "joint", "Steps traveling together (%)", 100),
        (survival, "ticks", "Steps alive out of 192", 1),
    ):
        for arm, name, color in (
            ("mutable", "Lethal pursuit in earlier generations", TEAL),
            ("harmless", "Harmless contact in earlier generations", ORANGE),
        ):
            values = factor * np.stack(
                [vector(arm, k, key) for k in ("founder", "copies", "relatives")]
            )
            ax.plot(range(3), values, color=color, alpha=0.22, lw=1.1)
            ax.plot(
                range(3),
                values.mean(1),
                color=color,
                lw=2.8,
                marker="o",
                ms=6,
                label=name,
            )
        ax.set(
            xlim=(-0.2, 2.2),
            xticks=[0, 1, 2],
            xticklabels=["Founder", "Copies", "Relatives"],
            ylabel=label,
        )
    travel.set_ylim(bottom=0)
    differences.axvline(0, ls=":", lw=1.3, color=GRAY)
    differences.axhline(0, ls=":", lw=1.3, color=GRAY)
    for arm, color in (("mutable", TEAL), ("harmless", ORANGE)):
        x = 100 * vector(arm, "relatives-copies", "joint")
        y = vector(arm, "relatives-copies", "ticks")
        differences.scatter(
            x, y, facecolor="white", edgecolor=color, lw=1.6, zorder=3, s=56
        )
        differences.scatter(x.mean(), y.mean(), color=color, s=80, marker="D", zorder=4)
    differences.set(
        xlabel="Change in close travel (percentage points)",
        ylabel="Change in steps alive",
        xlim=(-4.6, 0.8),
        ylim=(-1.9, 2.0),
    )
    finish(
        fig,
        root / "relatives.png",
        "Faint lines and open circles are the seven follow-up blocks. Bold lines and diamonds are their means. At right the same networks steer mixed groups or groups of copies.",
        legend=travel,
        columns=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/relatives"))
    plot(**vars(parser.parse_args()))
