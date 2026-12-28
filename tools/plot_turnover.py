"""Persistence in continuous populations and behavior on fresh ground."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, MUTED, ORANGE, TEAL, VIOLET, dots, finish, panels

ARMS = (
    ("mutable", "Mutation", TEAL, "o"),
    ("standing", "Copy", BLUE, "s"),
    ("redraw", "Redraw", GRAY, "^"),
    ("masked", "Hidden", ORANGE, "D"),
    ("harmless", "Harmless", VIOLET, "v"),
)


def plot(root):
    evolution = load(root / "descent" / "summary.json")
    assays = load(root / "garden" / "summary.json")
    assert evolution["seeds"] == assays["seeds"]
    seeds = [str(s) for s in assays["seeds"][1:]]
    x = np.arange(len(evolution["ticks"]))
    fig, (pop, travel, survival) = panels(
        "Longer lives with less collective travel",
        (
            "During 8,192 steps of reproduction",
            "Fresh ground, no hunter",
            "Fresh ground, lethal hunter",
        ),
        width=15.6,
        height=5.3,
        space=0.33,
        left=0.065,
        bottom=0.25,
    )
    for i, (arm, label, color, shape) in enumerate(ARMS):
        y = 100 * np.array(evolution["means"][arm + ".active"])
        pop.plot(
            x,
            y,
            marker=shape,
            c=color,
            label=label,
            lw=1.6,
            ms=5,
            markerfacecolor="white" if i in (1, 3) else color,
        )
        for ax, k, scale in ((travel, "joint", 100), (survival, "ticks", 1)):
            scores = [
                scale * assays["fits"][s][arm]["all"]["vs_random." + k] for s in seeds
            ]
            dots(ax, i, scores, color, shape, spread=0.09)
    pop.set_xticks(x, ["256", "512", "1,024", "2,048", "4,096", "8,192"])
    pop.set(
        ylim=(0, 106), xlabel="Decisions elapsed", ylabel="Worlds still occupied (%)"
    )
    for ax in (travel, survival):
        ax.set_xlim(-0.49, 4.48)
        ax.set_xticks(range(5), [x[1] for x in ARMS])
        ax.tick_params(axis="x", labelsize=9.5)
        ax.grid(axis="x", visible=False)
        ax.axhline(0, c=MUTED, lw=1)
        ax.set_xlabel("Descendants − random families")
    travel.set_ylabel("Close travel (percentage points)")
    survival.set_ylabel("Steps alive per body out of 192")
    finish(
        fig,
        root / "turnover.png",
        "Births change the population at left. Each fresh trial starts with 14 bodies. Empty worlds contribute zero to paired changes. Open points show seven hunter blocks and filled symbols show means.",
        legend=pop,
        columns=5,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/turnover"))
    plot(**vars(parser.parse_args()))
