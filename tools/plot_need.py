"""A matched history, a free choice and lifetime survival for every fit."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels


def plot(root):
    summary = load(root / "summary.json")
    fits = summary["fits"]
    fig, (probe, free, life) = panels(
        "The same risk after different histories",
        (
            "One controlled meal",
            "Both surfaces tried and harmful",
            "Free choices over a lifetime",
        ),
        width=16.5,
        height=5.8,
        left=0.056,
        bottom=0.26,
        space=0.35,
    )

    def values(key):
        return np.array(
            [x[0] if x is not None else np.nan for x in fits["immediate." + key]]
        )

    x = np.arange(1, 1 + len(summary["seeds"]))
    for ax in (probe, free, life):
        ax.axvspan(0.5, 1.5, color="#eaf1f1", zorder=0)
        ax.grid(axis="x", visible=False)
        ax.set(xlabel="Training fit", xticks=x, xlim=(0.45, len(x) + 0.55))
    for ax, a, b, label_a, label_b, ylabel in (
        (
            probe,
            "harmful.familiar.current.conflict",
            "harmful.familiar.intact.conflict",
            "Last readings",
            "Whole history",
            "Hungry minus frail (points)",
        ),
        (
            free,
            "frail.tried.intake",
            "hungry.tried.intake",
            "Eating kills",
            "Waiting kills",
            "Chose to eat (%)",
        ),
    ):
        low, high = values(a) * 100, values(b) * 100
        ax.vlines(x, low, high, lw=1.4, color=GRAY)
        ax.scatter(x, low, marker="s", color=BLUE, label=label_a, zorder=3, s=27)
        ax.scatter(x, high, color=ORANGE, label=label_b, zorder=4, s=31)
        ax.set(ylabel=ylabel, ylim=(-6, 126), yticks=[0, 25, 50, 75, 100])
        ax.legend(
            loc="upper left",
            ncol=2,
            fontsize=9,
            frameon=False,
            columnspacing=1.0,
            handletextpad=0.4,
        )
    alive = values("lifetime")
    last = values("lost_on_death")
    other = values("lost") - last
    life.bar(x, alive, color=TEAL, label="Alive", width=0.72)
    life.bar(x, last, bottom=alive, color=VIOLET, label="Lost at death", width=0.72)
    life.bar(
        x, other, bottom=alive + last, color="#bdcdd1", label="Lost earlier", width=0.72
    )
    life.set(ylim=(0, 48), ylabel="Steps per starting body")
    life.legend(
        loc="upper left",
        ncol=3,
        fontsize=8.6,
        frameon=False,
        columnspacing=0.92,
        handlelength=0.95,
        handletextpad=0.35,
    )
    finish(
        fig,
        root / "need.png",
        "Each column follows one immediate controller. Fit 1 (shaded) informed the design. In the last panel each stack reaches the survival ceiling with perfect foresight.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/need"))
    plot(parser.parse_args().root)
