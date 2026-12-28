"""Separate the effect of cost, shared parents, and repeated demographic draws."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels

PAIRING = ((0.0, ORANGE, "o"), (0.01, VIOLET, "^"), (0.1, TEAL, "D"), (1.0, BLUE, "s"))


def plot(root):
    trials = load(root / "summary.json")["fits"]
    fresh = load(root / "replication" / "summary.json")
    fig, (a, b, c) = panels(
        "Who keeps the ability to emit?",
        (
            "Selection at the trained cost",
            "Effect of price and isolation",
            "Fresh population draws",
        ),
        width=14.4,
        height=5.25,
        space=0.32,
        bottom=0.25,
    )

    def series(price, r):
        return np.array(
            [
                case["mean"]
                for tr in trials
                for case in tr["cases"]
                if case["treatment"] == price and case["r"] == r
            ]
        )

    for ax in (a, b, c):
        ax.axhline(0.5, ls="--", lw=0.9, color=GRAY)
        ax.set(ylim=(-0.045, 1.055), ylabel="Fraction able to emit")
    for j, (r, color, marker) in enumerate(PAIRING):
        y = series("paid", r)
        a.plot(
            y.mean(0),
            color=color,
            lw=2,
            marker=marker,
            ms=4,
            markevery=64,
            label=f"{100 * r:g}% forced pairing",
        )
        for index, price in enumerate(("free", "paid", "expensive", "isolated")):
            dots(
                b,
                index + 0.185 * (j - 1.5),
                series(price, r)[:, -1],
                color,
                marker,
                spread=0.045,
            )
        if j in (0, 2):
            for index, price in enumerate(("free", "paid", "neutral")):
                site = fresh["conditions"].index([price, r])
                v = np.array(fresh["summary"]["by_fit"])[:, site]
                dots(c, index + 0.105 * (j - 1), v, color, marker, spread=0.048)
    a.set(xlabel="Generation", xticks=[0, 96, 192, 288, 384])
    b.set(
        xticks=range(4),
        xticklabels=["Free", ".008", ".08", "Isolated\n.008"],
        xlim=(-0.55, 3.55),
    )
    c.set(
        xticks=range(3),
        xticklabels=["Free", ".008", "Equal\nweights"],
        xlim=(-0.5, 2.5),
    )
    finish(
        fig,
        root / "selection.png",
        "Open symbols show fits. Filled symbols show averages at generation 384. Left and center use 128 populations per fit. Right uses 1,024 new populations per fit.",
        legend=a,
        columns=2,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/maintenance"))
    plot(p.parse_args().root)
