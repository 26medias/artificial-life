"""Read the same paired histories through different local receptive fields."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, PALE, TEAL, finish, paired_row, panels

SETTINGS = (
    ("visible", "Original .22"),
    ("partial", "Offset .18"),
    ("aligned", "Aligned"),
    ("coarse", "32 rays"),
    ("fine", "128 rays"),
    ("delay", "Longer delay"),
    ("rotated", "Rotate bodies"),
    ("unrelated", "Earlier colors"),
    ("scrambled", "Shuffle rays"),
    ("constant", "Hide injury"),
    ("erase", "Erase matrix"),
    ("exchange", "Swap matrices"),
    ("reverse", "Invert display"),
)


def plot(root):
    base = load(root / "evaluation" / "summary.json")
    shift = load(root / "shift" / "summary.json")
    # inspect_neighborhood checks each prediction bit for bit. Here we compare
    # the mean of differences with a difference of means in float64.
    if base["seeds"] != shift["seeds"] or not np.allclose(
        base["fits"]["local.visible.gap"],
        [[v[0]] for v in shift["fits"]["magnitude.gap"]],
        rtol=0,
        atol=np.finfo(np.float64).eps,
    ):
        raise ValueError("Altered original responses")
    fig, (fits, transfer, curve) = panels(
        "A memory can link events on different rays",
        (
            "Intact minus injured recipient",
            "Changing one thing at a time",
            "Moving the writer’s field",
        ),
        width=18.2,
        height=7,
        left=0.061,
        bottom=0.21,
        space=0.53,
    )
    skip = len(base["development"])
    x = np.arange(1, 1 + base["units"])
    for name, label, color, marker in (
        ("point.visible", "Same ray", GRAY, "s"),
        ("local.visible", "Nine rays", TEAL, "o"),
        ("local.scrambled", "Nine rays, shuffled", ORANGE, "^"),
    ):
        y = np.array(base["fits"][name + ".gap"][skip:])[:, 0] * 100
        fits.scatter(x, y, s=35, c=color, marker=marker, label=label, zorder=3)
    fits.set(
        xlim=(0.5, len(x) + 0.5),
        xticks=x,
        xlabel="Follow-up in seed order",
        ylabel="Opening difference (points)",
        ylim=(-15, 62),
    )
    transfer.axvline(0, color=GRAY, lw=1)
    for j, (key, _) in enumerate(SETTINGS):
        paired_row(
            transfer,
            base,
            "local." + key + ".gap",
            len(SETTINGS) - 1 - j,
            TEAL,
            scale=100,
            spread=0.22,
        )
    transfer.set_yticks(
        range(len(SETTINGS) - 1, -1, -1), [label for _, label in SETTINGS]
    )
    transfer.set(
        ylim=(-0.7, len(SETTINGS) - 0.3),
        xlim=(-62, 62),
        xlabel="Nine rays (percentage points)",
    )
    theta = 360 * np.array(shift["distances"]) / 64
    results = shift["estimates"]["magnitude.gap"]
    low, high = np.array(results["percentiles"]).T * 100
    curve.axhline(0, color=GRAY, lw=1)
    curve.axvline(90, color=PALE, lw=1.5)
    for row in shift["fits"]["magnitude.gap"][skip:]:
        curve.plot(theta, np.array(row) * 100, color=GRAY, lw=0.8, alpha=0.32)
    curve.fill_between(theta, low, high, alpha=0.24, color=BLUE)
    curve.plot(
        theta, np.array(results["mean"]) * 100, lw=2, marker="o", ms=5, color=BLUE
    )
    curve.set(
        xticks=(0, 45, 90, 135, 180),
        ylim=(-15, 62),
        xlabel="Offset in either direction (degrees)",
        ylabel="Opening difference (points)",
    )
    finish(
        fig,
        root / "neighborhood.png",
        "Each comparison uses 11 pairs of trained networks. Center shows fits, means and paired 95% intervals. At right the pale lines show fits and the blue band gives pointwise intervals for an exploratory test.",
        legend=fits,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/neighborhood"))
    plot(parser.parse_args().root)
