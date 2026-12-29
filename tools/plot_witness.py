"""The effect of pairing training lives and changing what a witness can see."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, PALE, TEAL, finish, paired_row, panels

CONDITIONS = (
    ("visible", "Visible"),
    ("constant", "Hide damage"),
    ("unrelated", "Earlier colors"),
    ("rotated", "Rotate feeders"),
    ("offset", "Sideways"),
    ("delay", "Long delay"),
    ("coarse", "32 rays"),
    ("fine", "128 rays"),
    ("erase", "Erase matrix"),
    ("exchange", "Swap matrix"),
    ("reverse", "Swap response"),
)


def plot(root):
    data = load(root / "comparison.json")
    fig, (fits, decisions, change) = panels(
        "What can an observer learn from another body’s injury?",
        (
            "Effect in each new fit",
            "Opening probability",
            "Intact recipient minus injured",
        ),
        width=18.4,
        height=6.9,
        bottom=0.205,
        left=0.065,
        space=0.54,
    )
    n = data["units"]
    skip = len(data["development"])
    positions = np.arange(1, n + 1)

    def values(group):
        return np.array(data["fits"][group + ".visible.gap"][skip:]).flatten() * 100

    single, pair = values("independent"), values("paired")
    fits.vlines(positions, single, pair, lw=2, color=PALE)
    for y, label, color, marker in (
        (single, "Independent training", GRAY, "s"),
        (pair, "Paired training", BLUE, "o"),
    ):
        fits.scatter(
            positions, y, s=29, marker=marker, color=color, zorder=4, label=label
        )
    fits.set(
        ylim=(-5, 103),
        xticks=positions,
        xlabel="Follow-up in seed order",
        ylabel="Opening difference (percentage points)",
    )
    fits.axhline(0, color=GRAY, lw=0.8)
    limits = np.arange(len(CONDITIONS))[::-1]
    for panel in (decisions, change):
        panel.set_yticks(limits, [label for _, label in CONDITIONS])
        panel.set_ylim(-0.6, len(CONDITIONS) - 0.4)
        panel.axhline(2.5, lw=1, color=GRAY)
        panel.axhline(5.5, lw=1, color=GRAY)
    for (treatment, _), i in zip(CONDITIONS, limits, strict=True):
        key = "paired." + treatment + "."
        for name, offset, color, marker, label in (
            ("safe", 0.16, TEAL, "o", "Intact recipient"),
            ("harmful", -0.16, ORANGE, "s", "Injured recipient"),
        ):
            p = data["estimates"][key + name]
            extent = np.array(p["percentiles"])[0] * 100
            decisions.hlines(i + offset, *extent, lw=2.3, color=color)
            decisions.scatter(
                p["mean"][0] * 100,
                i + offset,
                zorder=3,
                color=color,
                marker=marker,
                s=36,
                label=label if treatment == "visible" else None,
            )
        paired_row(change, data, key + "gap", i, BLUE, spread=0.24, scale=100)
    decisions.set(xlabel="Paired training (%)", xlim=(-4, 104))
    change.axvline(0, color=GRAY, lw=1)
    change.set(
        xticks=(-100, -50, 0, 50, 100),
        xlim=(-108, 108),
        xlabel="Paired training (percentage points)",
    )
    for handle, label in zip(*decisions.get_legend_handles_labels(), strict=True):
        fits.scatter(
            [],
            [],
            color=handle.get_facecolor(),
            marker="o" if label.startswith("Intact") else "s",
            label=label,
        )
    finish(
        fig,
        root / "witness.png",
        f"The same offer follows two histories. Only the earlier assignment of injury differs. Open circles on the right show {n} fits. Filled markers and horizontal intervals in the last two panels show means and paired 95% intervals.",
        legend=fits,
        columns=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/witness"))
    plot(parser.parse_args().root)
