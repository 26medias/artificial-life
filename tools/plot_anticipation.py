"""Contrast motor choices under conflicting cues and net benefit during free lives."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    fits = data["fits"]

    def values(k):
        return np.array([r[k] for r in fits])

    fig, (left, mid, right) = panels(
        "Which experience guides the next movement?",
        ("Unseen combinations", "Change just the private scores", "Free movement"),
        width=15.8,
        height=5.45,
        space=0.34,
        bottom=0.25,
    )
    for ax in (left, mid, right):
        ax.axhline(0, color=GRAY, lw=1)
        ax.grid(axis="x", visible=False)
    for i, (law, label, color, shape) in enumerate(
        [
            ("material", "Material predicts outcome", TEAL, "o"),
            ("motion", "Speed predicts outcome", ORANGE, "s"),
        ]
    ):
        offset = (i - 0.5) * 0.25
        for ax, arms in (
            (left, ("adaptive", "fixed", "original")),
            (mid, ("adaptive", "flat", "swapped")),
        ):
            for j, arm in enumerate(arms):
                dots(
                    ax,
                    j + offset,
                    values(f"pair.{law}.crossed.contact.{arm}"),
                    color,
                    shape,
                    label=label if ax is left and j == 0 else None,
                    spread=0.075,
                )
        for j, condition in enumerate(("stable", "reversal", "drift")):
            key = f"free.{law}.{condition}.net."
            dots(
                right,
                j + (i - 1) * 0.23,
                values(key + "adaptive") - values(key + "fixed"),
                color,
                shape,
                spread=0.065,
            )
    for j, condition in enumerate(("stable", "reversal", "drift")):
        key = f"free.mean.{condition}.net."
        dots(
            right,
            j + 0.23,
            values(key + "adaptive") - values(key + "fixed"),
            BLUE,
            "D",
            label="Both laws" if j == 0 else None,
            spread=0.065,
        )
    for ax, labels in (
        (left, ["Adaptive", "Fixed", "Original"]),
        (mid, ["Intact", "Cleared", "Exchanged"]),
    ):
        ax.set(
            xlim=(-0.5, 2.5),
            ylim=(-1.13, 1.13),
            xticks=range(3),
            xticklabels=labels,
            yticks=np.arange(-1, 1.01, 0.5),
            ylabel="Contact gap",
            xlabel="Helpful minus harmful contact probability",
        )
    right.set(
        xticks=range(3),
        xticklabels=["Stable", "Reversal", "Drift"],
        xlim=(-0.5, 2.5),
        xlabel="Change to the world",
        ylabel="Net gain with adaptive minus fixed",
    )
    # Share one legend across the three panels.
    left.scatter([], [], s=46, marker="D", color=BLUE, label="Both laws")
    finish(
        fig,
        root / "anticipation.png",
        "Each small circle represents one trained pair. Large marks give means. The left and center panels use six imposed contacts. The right panel includes all 96 ticks of freely chosen action.",
        legend=left,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/anticipation/evaluation"))
    plot(**vars(p.parse_args()))
