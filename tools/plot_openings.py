"""Distinguish past openings along a path from a change in time alive."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels


def plot(root):
    report = load(root / "summary.json")
    m = report["means"]
    est = report["intervals"]["estimates"]
    fig, (meal, life, effect) = panels(
        "What happens when bodies can eat from each other’s tracks?",
        (
            "Where did the meal come from?",
            "Life with a lethal hunter",
            "How much did sharing add?",
        ),
        width=16.6,
        height=6.1,
        left=0.064,
        space=0.36,
        bottom=0.27,
    )
    cases = ("ordinary", "scrambled", "masked", "adapted")
    x = np.arange(len(cases))
    total = np.zeros(len(cases))
    for part, color, label in [
        ("solo", GRAY, "Own"),
        ("together", ORANGE, "Same step"),
        ("earlier", TEAL, "Earlier"),
    ]:
        y = 100 * np.array([m[f"lethal.shared.{case}.{part}_share"] for case in cases])
        meal.bar(x, y, bottom=total, color=color, width=0.73, label=label)
        if part == "earlier":
            for i, v in enumerate(y):
                meal.text(
                    i,
                    total[i] + v / 2,
                    f"{v:.1f}",
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=10,
                    weight="bold",
                )
        total += y
    meal.grid(axis="x", visible=False)
    meal.set(
        xticks=x,
        xticklabels=["True", "Rotated", "Blank", "Adapted"],
        ylim=(0, 117),
        ylabel="Share of food (%)",
        xlabel="Peer readings or training history",
    )
    meal.legend(
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.1,
        handlelength=1.3,
    )
    for arm, label, color, marker in [
        ("ordinary", "True motion", TEAL, "o"),
        ("scrambled", "Rotated", ORANGE, "s"),
        ("masked", "Blank", VIOLET, "^"),
    ]:
        y = [m[f"lethal.{a}.{arm}.ticks"] for a in ("restricted", "shared")]
        life.plot([0, 1], y, color=color, marker=marker, lw=2.4, label=label)
        for i, v in enumerate(y):
            life.text(
                i + (-0.065 if i == 0 else 0.065),
                v + ({"scrambled": 1, "masked": -1.6}.get(arm, 0) if i == 0 else 0),
                f"{v:.1f}",
                color=color,
                va="center",
                ha="right" if i == 0 else "left",
                fontsize=10,
            )
    life.set(
        xlim=(-0.32, 1.35),
        ylim=(68, 158),
        xticks=[0, 1],
        xticklabels=["Restricted", "Shared"],
        xlabel="Access to earlier openings",
        ylabel="Mean steps alive",
    )
    life.legend(
        frameon=False,
        fontsize=9.4,
        ncol=3,
        columnspacing=1.1,
        handlelength=1.5,
        loc="upper center",
    )
    effect.axvline(0, lw=1.2, color=GRAY, ls=":")
    for i, (stage, kind, color) in enumerate(
        [
            ("lethal", "motion", TEAL),
            ("lethal", "fixed_motion", BLUE),
            ("harmless", "motion", VIOLET),
        ]
    ):
        key = f"{stage}.interaction.{kind}.ticks"
        samples = [report["fits"][str(s)][key] for s in report["seeds"][1:]]
        effect.scatter(
            samples,
            i + np.linspace(-0.15, 0.15, len(samples)),
            facecolor="white",
            edgecolor=color,
            zorder=2,
        )
        effect.hlines(i + 0.28, *est[key]["percentiles"][0], color=color, lw=2.5)
        effect.plot(m[key], i + 0.28, color=color, marker="D", ms=6)
    effect.set(
        yticks=[0, 1, 2],
        yticklabels=["Lethal", "Fixed\nground", "Harmless"],
        ylim=(2.65, -0.42),
        xlabel="Extra survival benefit of true motion (steps)",
    )
    finish(
        fig,
        root / "openings.png",
        "Earlier work by others is counted last. The right panel compares true with rotated motion under shared and restricted access. Circles show seven searches. Diamonds give means with 95% intervals.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/openings"))
    plot(**vars(parser.parse_args()))
