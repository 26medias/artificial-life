"""Plot all retraining conditions and the performance of competing lineages."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    checks = load(root / "checks.json")
    main = load(root / "summary.json")["main"]
    fig, (train, fresh, match) = panels(
        "Does seeing other bodies during training help a lineage compete?",
        (
            "Return during training",
            "Learning to move from a fresh start",
            "Share of time lived in competition",
        ),
        width=16.5,
        height=5.72,
        left=0.061,
        bottom=0.266,
        space=0.31,
    )
    time = checks["updates"]
    seeds = checks["seeds"][1:]
    for k, title, color, style in (
        ("visible", "Visible", TEAL, "-"),
        ("dark", "Dark", VIOLET, ":"),
        ("transparent", "Transparent", BLUE, "--"),
        ("fresh", "Fresh", ORANGE, "-."),
    ):
        row = checks["curves"][k]
        y = np.array([row[str(seed)]["net"] for seed in seeds])
        train.plot(time, 1000 * y.mean(0), color=color, ls=style, lw=2.2, label=title)
    train.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
        fontsize=9.2,
        ncol=2,
    )
    train.axhline(0, color=GRAY, lw=1.1)
    train.set(ylabel="Net per 1,000 living decisions")
    for seed in seeds:
        y = np.array(checks["curves"]["fresh"][str(seed)]["effort"])
        fresh.plot(time, 100 * y, color=ORANGE, alpha=0.76, lw=1.35)
        fresh.scatter(time[-1], 100 * y[-1], color=ORANGE, s=16, zorder=3)
    fresh.set(ylabel="Active movement (%)", ylim=(-2, 83))
    for ax in (train, fresh):
        ax.set(
            xticks=[25, 100, 200, 300, 400, 500],
            xlim=(10, 517),
            xlabel="Training update",
        )
    match.axhline(50, color=GRAY, ls=":", lw=1.4)
    match.grid(axis="x", visible=False)
    for i, k in enumerate(("dark", "transparent", "fresh", "transfer")):
        y = np.array([row[k] for row in checks["advantages"][1:]])
        dots(match, i, 50 * (1 + y), TEAL, spread=0.16)
        v = main["intervals"]["estimates"]["match_" + k]
        bounds = 50 * (1 + np.array(v["percentiles"][-1]))
        match.vlines(i, *bounds, lw=3.4, color=TEAL, zorder=2)
    match.set(
        xticks=range(4),
        xticklabels=["Dark", "Transparent", "Fresh", "Isolated"],
        xlim=(-0.48, 3.48),
        ylim=(42, 75),
        yticks=[45, 50, 55, 60, 65, 70, 75],
        ylabel="Visible-trained lineage (%)",
        xlabel="Competing policy",
    )
    finish(
        fig,
        root / "residents.png",
        "The left panel averages seven training runs. Each center line and open circle represents a run. Competition used visible bodies for both lineages. Thick bars show 95% intervals.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("results/residents/evaluation")
    )
    plot(**vars(parser.parse_args()))
