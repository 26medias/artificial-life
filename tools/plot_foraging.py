"""Plot survival across body changes, internal interventions and restricted routes."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from alife.experiments.foraging import BODIES
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")["records"]
    fig, (a, b, c) = panels(
        "Can a policy for passing materials feed a moving body?",
        (
            "Surviving to tick 96",
            "What a walker relies on",
            "What if it cannot go back?",
        ),
        width=15.6,
        height=5.6,
        bottom=0.26,
        space=0.29,
    )

    def series(mode, body, condition, metric="time"):
        return [r["bodies"][body][condition][metric] for r in data if r["mode"] == mode]

    for ax in (a, b, c):
        ax.grid(axis="x", visible=False)
    labels = (
        ("grounded", TEAL, "o"),
        ("latent", BLUE, "s"),
        ("decoded", VIOLET, "^"),
        ("immediate", "#427c37", "v"),
        ("fixed", ORANGE, "D"),
        ("uniform", GRAY, "X"),
    )
    for i, (mode, color, marker) in enumerate(labels):
        for j, kind in enumerate(BODIES):
            dots(
                a,
                j + (i - 2.5) * 0.144,
                series(mode, kind, "usual", "terminal"),
                color,
                marker,
                spread=0.045,
                label=mode.capitalize() if j == 0 else None,
            )
    a.set(
        ylabel="Fraction alive",
        ylim=(-0.03, 1.02),
        xticks=range(4),
        xticklabels=["Rooted", "2D", "3D", "Graph"],
        xlim=(-0.55, 3.55),
    )
    base = series("grounded", "walker", "usual")
    b.axhline(0, color=GRAY, ls="--", lw=0.9)
    for j, (condition, color) in enumerate(
        (("no_recall", ORANGE), ("clamp", VIOLET), ("shuffled", TEAL), ("full", BLUE))
    ):
        y = series("grounded", "walker", condition)
        dots(b, j, [i - k for i, k in zip(y, base, strict=True)], color, spread=0.11)
    b.set(
        xlim=(-0.5, 3.5),
        xticks=range(4),
        xticklabels=[
            "Block\nrecall",
            "Clamp\npools",
            "Shuffle\nfield",
            "Full\nrenewal",
        ],
        ylabel="Change in ticks alive",
    )
    for j, (condition, color, marker, label) in enumerate(
        (
            ("usual", TEAL, "o", "Unrestricted"),
            ("no_return", ORANGE, "D", "Block return"),
            ("no_alternative", BLUE, "s", "Block other"),
        )
    ):
        for i in range(2):
            name = (
                ("full" if i else "usual")
                if condition == "usual"
                else ("full_" if i else "") + condition
            )
            dots(
                c,
                i + 0.22 * (j - 1),
                series("grounded", "walker", name),
                color,
                marker,
                label=label if i == 0 else None,
                spread=0.067,
            )
    c.set(
        xlim=(-0.5, 1.5),
        xticks=[0, 1],
        xticklabels=["Limited renewal", "Full renewal"],
        ylabel="Ticks alive",
        ylim=(0, 99),
    )
    c.legend(loc="lower left", frameon=False)
    finish(
        fig,
        root / "survival.png",
        "Each open circle is one trained policy. Filled symbols show averages. Center and right use the grounded 2D walkers. The route intervention removes a motor option after scoring.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/foraging"))
    plot(p.parse_args().root)
