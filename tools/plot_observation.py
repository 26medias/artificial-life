"""A first meal, a false lead, and the limits of the earlier observation."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels

MODELS = (
    ("field", "Field memory", TEAL, "o"),
    ("hybrid", "Hybrid", BLUE, "s"),
    ("recurrent", "Recurrent", ORANGE, "^"),
)


def plot(root):
    data = load(root / "evaluation" / "summary.json")
    fig, (a, b, c) = panels(
        "Can an observer learn before its first meal?",
        (
            "First consumer learns by eating",
            "Observer’s first choice",
            "Exchange a private memory",
        ),
        width=15.6,
        height=5.72,
        bottom=0.27,
        left=0.062,
        space=0.3,
    )
    for ax in (a, b, c):
        ax.axhline(50, color=GRAY, linestyle=":", lw=1.2)
        ax.set_ylim(-4, 104)
    trajectories = np.array(
        [row["main"]["sources"]["full"]["resident"] for row in data["fits"]]
    )
    x = np.arange(1, trajectories.shape[1] + 1)
    for r in trajectories:
        a.plot(x, 100 * r, lw=0.9, color=GRAY, alpha=0.6)
    a.plot(x, 100 * trajectories.mean(0), lw=2, color=TEAL, marker="o", ms=5)
    a.set(xticks=x, xlabel="Meal", ylabel="Beneficial choices (%)")

    def values(model, case):
        return 100 * np.array(
            [row["main"]["actors"][model][case]["first"] for row in data["fits"]]
        )

    for i, (model, label, color, marker) in enumerate(MODELS):
        for j, item in enumerate(("full", "blank", "last", "wait")):
            dots(
                b,
                j + 0.24 * (i - 1),
                values(model, item),
                color,
                marker,
                label=label if j == 0 else None,
                spread=0.055,
            )
    b.set(
        xticks=range(4),
        xticklabels=["All", "None", "Last\nonly", "All, then\nwait 16"],
        xlim=(-0.57, 3.57),
        ylabel="Probability of benefit (%)",
    )
    for i, item in enumerate(("full", "swap_field", "swap_other", "reverse")):
        dots(c, i, values("field", item), TEAL if i % 2 == 0 else ORANGE, spread=0.13)
    c.set(
        xticks=range(4),
        xticklabels=["Usual", "Matrix\nonly", "Rest of\nstate", "Entire\nstate"],
        xlim=(-0.48, 3.48),
        ylabel="Probability of benefit (%)",
    )
    finish(
        fig,
        root / "observation.png",
        "Center shows how much of the earlier supply history was visible. At right, some or all state comes from a world where the first consumer learned opposite preferences. Six fits.",
        legend=b,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/observation"))
    plot(p.parse_args().root)
