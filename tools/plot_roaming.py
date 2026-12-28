"""Separate the effects of sensing the body's needs and recalling a material."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels

SETTINGS = (
    ("anchor", "Anchored, full"),
    ("stride", "Moving, full"),
    ("limited_anchor", "Anchored, 25%"),
    ("limited_stride", "Moving, 25%"),
    ("shared", "Eight moving, 25%"),
)


def plot(root):
    report = load(root / "summary.json")
    fig, axes = panels(
        "From passing meals to changing the ground",
        ("Time alive", "Access to both reserves", "Access to recall"),
        width=15.2,
        height=5.7,
        left=0.125,
        bottom=0.26,
        space=0.16,
    )
    y = np.arange(len(SETTINGS))[::-1]
    for j, (ax, mode, ink, label) in enumerate(
        zip(
            axes,
            ("immediate", "immediate-fixed", "immediate-blocked"),
            (BLUE, TEAL, ORANGE),
            (
                "Steps survived (of 48)",
                "Steps gained vs fixed readings",
                "Steps gained vs blocked recall",
            ),
            strict=True,
        )
    ):
        if j:
            ax.axvline(0, color=GRAY, lw=1.1, ls="--")
        ax.set(yticks=y, ylim=(-0.6, 4.6), xlabel=label)
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_yticklabels([v for _, v in SETTINGS])
            ax.set_xlim(0, 48)
        for pos, (setting, _) in zip(y, SETTINGS, strict=True):
            key = f"{setting}.{mode}.lifetime"
            est = report["estimates"][key]
            raw = np.array(report["fits"][key])[1:, 0]
            ax.scatter(
                raw,
                pos + np.linspace(-0.18, 0.18, len(raw)),
                s=19,
                facecolors="white",
                edgecolors=ink,
                lw=1,
                zorder=3,
            )
            ax.hlines(pos, *est["percentiles"][0], color=ink, lw=2.5, zorder=4)
            ax.scatter(est["mean"][0], pos, color=ink, s=40, zorder=5)
    finish(
        fig,
        root / "roaming.png",
        "Open circles show individual follow-up fits. Filled dots and lines give means and pointwise 95% intervals. The percentage is how much of the missing food returns each step.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/roaming"))
    plot(parser.parse_args().root)
