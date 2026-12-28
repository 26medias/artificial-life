"""Contrast sampling, food and sensory scale in transferred choice circuits."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, panels

SERIES = (
    ("rise", "Rise", TEAL),
    ("fixed", "Fixed", ORANGE),
    ("values", "Meal average", BLUE),
    ("constant", "Rise, constant reading", GRAY),
)


def plot(root):
    summary = load(root / "summary.json")
    est = summary["intervals"]["estimates"]
    fig, (choice, food, scale) = panels(
        "From opening a filter to steering a body",
        (
            "Use of the rough motor",
            "After scraping begins to work",
            "Change only the meal reading",
        ),
        width=16.8,
        height=5.95,
        left=0.056,
        space=0.47,
        bottom=0.25,
    )
    choice.axvline(32.5, ls=":", lw=1.4, color=GRAY)
    for arm, label, color in SERIES:
        cells = [
            load(root / f"{arm}-{seed}.json.gz")["outcomes"]["start"]["curve"]
            for seed in summary["seeds"]
        ]
        curve = np.asarray(cells)[..., 1].mean((0, 2))
        choice.plot(
            np.arange(1, 65),
            100 * curve,
            color=color,
            label=label,
            lw=2.2,
            ls="--" if arm == "constant" else "-",
        )
    choice.set(
        xlabel="Choice",
        ylabel="Choices using rough motor (%)",
        xticks=[1, 16, 32, 48, 64],
        ylim=(-2, 102),
        xlim=(1, 64),
    )
    choices = [
        ("rough", "Always rough", VIOLET),
        *SERIES[:3],
        ("founders", "Founders", GRAY),
        SERIES[3],
        ("smooth", "Always smooth", GRAY),
    ]
    for i, (arm, _, color) in enumerate(choices):
        item = est[arm + ".start.future"]
        value = item["mean"][0]
        food.plot(item["percentiles"][0], [i, i], lw=2, color=color)
        food.scatter(value, i, color=color, s=34, zorder=3)
        food.text(value + 3, i, f"{value:.1f}", va="center", fontsize=9, color=color)
    food.set(
        yticks=np.arange(len(choices)),
        yticklabels=[it[1] for it in choices],
        xlim=(0, 111),
        ylim=(len(choices) - 0.55, -0.45),
        xlabel="Food in the last 32 choices",
    )
    food.grid(axis="y", visible=False)
    scale.axhline(0, ls=":", color=GRAY, lw=1.5)
    for i, (name, suffix) in enumerate(
        (("scaled_half", "_half"), ("rise-fixed", ""), ("scaled_double", "_double"))
    ):
        a, b = (
            np.asarray(summary["by_motor"][arm + suffix + ".start.future"])
            for arm in ("rise", "fixed")
        )
        scale.scatter(
            i + np.linspace(-0.14, 0.14, len(a)),
            a - b,
            s=28,
            edgecolor=GRAY,
            facecolor="white",
            zorder=3,
        )
        x = est[name + ".start.future"]
        scale.plot([i, i], x["percentiles"][0], color=TEAL, lw=3, zorder=4)
        scale.scatter(i, x["mean"][0], marker="D", color=TEAL, s=58, zorder=5)
    scale.set(
        xlim=(-0.44, 2.44),
        xticks=[0, 1, 2],
        xticklabels=["Half", "Original", "Double"],
        ylabel="Extra food for rise over fixed",
        xlabel="Reading from the same size meal",
    )
    finish(
        fig,
        root / "mobile-trials.png",
        "Scraping starts to expose food after choice 32. Bars give 95% intervals over 64 paired populations. At right each circle is one of eight motor pairs and diamonds show the overall mean.",
        legend=choice,
        columns=4,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/mobile-trials"))
    plot(**vars(parser.parse_args()))
