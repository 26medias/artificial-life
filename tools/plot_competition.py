"""Census trajectories and the fate of an inherited visual policy."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    ticks = np.array(data["ticks"])
    fig, (left, mid, right) = panels(
        "Which lineage gets more time in the habitat?",
        (
            "Mixed founders over time",
            "One point per trained pair",
            "Extinction with a single controller",
        ),
        width=15.5,
        height=5.5,
        left=0.061,
        bottom=0.265,
        space=0.37,
    )
    for i, (key, label, color, mark) in enumerate(
        (
            ("training", "Step costs .016", TEAL, "o"),
            ("cheap", "Step costs .004", BLUE, "s"),
        )
    ):
        result = data["main"]["contrasts"]["estimates"][key + ".advantage"]
        lo, hi = np.asarray(result["percentiles"]).T * 100
        left.fill_between(ticks, lo, hi, color=color, alpha=0.13, lw=0)
        left.plot(
            ticks,
            np.array(result["mean"]) * 100,
            marker=mark,
            color=color,
            label=label,
            lw=2,
        )
        points = [100 * f[key]["means"]["advantage"][-1] for f in data["fits"]]
        x = np.arange(len(points)) + (i - 0.5) * 0.22
        mid.scatter(x, points, marker=mark, s=38, color=color, zorder=4)
    left.set(
        xticks=ticks, xlabel="Tick", ylabel="Difference in shares of time lived (pp)"
    )
    mid.set(
        xticks=range(len(points)),
        xticklabels=[str(k)[-2:] for k in data["seeds"]],
        xlabel="Last digits of seed",
        ylabel="Difference at tick 1,000 (pp)",
    )
    mid.axvspan(-0.5, 0.5, color="#efece4")
    mid.set_xlim(-0.56, len(points) - 0.44)
    for ax in (left, mid):
        ax.axhline(0, color=GRAY, lw=1)
    for i, (name, color) in enumerate(
        (
            ("history", TEAL),
            ("snapshot", ORANGE),
            ("no_motion", GRAY),
            ("no_binding", GRAY),
        )
    ):
        rates = [100 * r[name]["means"]["extinct"][-1] for r in data["fits"][1:]]
        dots(right, i, rates, color, spread=0.08)
    right.set(
        xticks=range(4),
        xticklabels=[
            "Four\nimages",
            "Single\nimage",
            "Repeat\npresent",
            "Mute\nstores",
        ],
        ylabel="Worlds empty after 1,000 ticks (%)",
        xlim=(-0.48, 3.48),
    )
    for ax in (mid, right):
        ax.grid(axis="x", visible=False)
    finish(
        fig,
        root / "competition.png",
        "Positive values favor the four-image lineage. Shading in the middle marks the pilot pair, excluded from the two outer panels. The last two groups modify the four-image controller.",
        legend=left,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/competition"))
    plot(**vars(p.parse_args()))
