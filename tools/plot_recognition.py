"""Separate changes in inherited offset, population persistence and fresh survival."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from alife.experiments.recognition import RATES
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    records = load(root / "gardens" / "summary.json")["records"]
    fig, (a, b, c) = panels(
        "What gets passed to the next generation?",
        ("Inherited offset", "Persistence of populations", "A new life in isolation"),
        width=14.8,
        height=5.45,
        bottom=0.255,
        space=0.33,
    )
    for ax in (a, b):
        ax.set(
            xlabel="Replacement probability per tick",
            xticks=[0, 0.1, 0.25, 0.5, 1],
            xticklabels=["0", ".1", ".25", ".5", "1"],
            xlim=(-0.055, 1.055),
        )
    a.axhline(0.625, ls="--", color=GRAY, lw=1)
    for j, (cost, color, marker, name) in enumerate(
        (("low", TEAL, "o", "Low cost"), ("high", ORANGE, "s", "High cost"))
    ):
        for ax, feature in ((a, "offset"), (b, "survival")):
            means = []
            for rate in RATES:
                v = [
                    r["populations"][f"walker-{cost}-{rate:g}"][feature]
                    for r in records
                ]
                dots(
                    ax,
                    rate + 0.015 * (2 * j - 1),
                    v,
                    color,
                    marker,
                    spread=0.009,
                    label=name if rate == 0 else None,
                )
                means.append(sum(v) / len(v))
            ax.plot(
                [p + 0.015 * (2 * j - 1) for p in RATES],
                means,
                lw=1.3,
                color=color,
                alpha=0.8,
            )
    a.set(ylabel="Last occupied mean", ylim=(0, 0.91))
    b.set(ylabel="Fraction occupied at tick 640", ylim=(-0.06, 1.06))
    for j, (source, color, marker, name) in enumerate(
        (
            ("stable", BLUE, "s", "Stable"),
            ("founders", GRAY, "D", "Founder"),
            ("rapid", ORANGE, "o", "Rapid"),
        )
    ):
        for i, world in enumerate(("stable", "rapid")):
            v = [r["garden"][source][world]["time"] for r in records]
            dots(
                c,
                i + 0.22 * (j - 1),
                v,
                color,
                marker,
                spread=0.059,
                label=name if i == 0 else None,
            )
    c.set(
        ylabel="Ticks alive out of 96",
        xticks=[0, 1],
        xticklabels=["Stable", "Rapid"],
        xlim=(-0.5, 1.5),
        xlabel="Test environment",
        ylim=(0, 99),
    )
    c.grid(axis="x", visible=False)
    c.legend(
        loc="lower left",
        frameon=False,
        title="Genome origin",
        fontsize=8.8,
        title_fontsize=9,
        ncols=2,
        columnspacing=0.9,
        handletextpad=0.3,
    )
    finish(
        fig,
        root / "selection.png",
        "Planar walkers. The dashed line marks the starting mean. The right panel compares genes from the two low-cost endpoints with founders at a common intermediate cost.",
        legend=a,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/recognition"))
    plot(p.parse_args().root)
