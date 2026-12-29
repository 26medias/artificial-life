"""Show the gap between a development success and transfer to independent fits."""

import argparse
from pathlib import Path

import numpy as np

from alife.analysis.odometry import WINDOWS
from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, PALE, TEAL, finish, paired_row, panels

TRAJECTORIES = (
    ("plane.disturbed.intact", "Plane", TEAL, "o"),
    ("plane.disturbed.erase", "Plane, erased", ORANGE, "s"),
    ("volume.disturbed.intact", "Volume", BLUE, "^"),
    ("volume.disturbed.erase", "Volume, erased", GRAY, "v"),
)


def plot(root):
    data = load(root / "evaluation" / "summary.json")
    fig, (replication, change, meal) = panels(
        "Can an individual navigate by its own movements?",
        (
            "Lower store in each fit",
            "Intact minus intervention",
            "Reach the other nutrient after eating",
        ),
        width=18,
        height=6.25,
        left=0.06,
        bottom=0.23,
        space=0.49,
    )
    fitted = data["fits"]
    n = len(data["seeds"])
    development = len(data["development"])
    order = np.arange(1, n + 1)
    replication.axvspan(0.5, development + 0.5, color=PALE, alpha=0.7)
    for j, (key, label, color, marker) in enumerate(TRAJECTORIES):
        values = np.array(fitted[key + ".late_reserve"])[:, 0]
        replication.scatter(
            order + 0.15 * (j - 1.5),
            100 * values,
            s=27,
            color=color,
            marker=marker,
            label=label,
            zorder=3,
        )
        visits = data["estimates"].get(key + ".visits.other")
        if visits is not None:
            meal.plot(
                WINDOWS,
                100 * np.array(visits["mean"]),
                color=color,
                marker=marker,
                ms=5,
                lw=1.6,
            )
    replication.set(
        xticks=order,
        xlim=(0.45, n + 0.55),
        ylim=(0, None),
        ylabel="Lower store (% of capacity)",
        xlabel="Fit in seed order · first shaded",
    )
    meal.set(
        xlabel="Subsequent movements",
        ylabel="Meals followed by the other nutrient (%)",
        xticks=WINDOWS,
        ylim=(0, 102),
        xscale="log",
    )
    meal.set_xticks(WINDOWS, [str(x) for x in WINDOWS])
    meal.minorticks_off()
    meal.axvline(15, lw=1, ls="--", color=GRAY)
    rows = [
        ("erase", "Erase direction"),
        ("reverse", "Reverse"),
        ("no_motion", "Hide motion"),
        ("no_pool", "Hide gland"),
        ("no_stores", "Hide reserves"),
        ("no_texture", "Hide mixture"),
        ("noisy", "More noise"),
    ]
    change.axvline(0, color=GRAY, lw=1.2)
    for j, (arm, _) in enumerate(rows):
        for delta, body, color, symbol in [
            (0.19, "plane", TEAL, "o"),
            (-0.19, "volume", BLUE, "^"),
        ]:
            paired_row(
                change,
                data,
                f"{body}.disturbed.intact-{arm}.late_reserve",
                len(rows) - 1 - j + delta,
                color,
                scale=100,
                spread=0.13,
                marker=symbol,
            )
    change.set_yticks(range(len(rows) - 1, -1, -1), [label for _, label in rows])
    change.set(ylim=(-0.55, len(rows) - 0.45), xlabel="Lower store (percentage points)")
    finish(
        fig,
        root / "odometry.png",
        f"Disturbed movement. Stores use moves 385–768. Open circles, filled markers and lines in the middle show {data['units']} follow-up fits, means and paired 95% intervals. The visit curves exclude development.",
        legend=replication,
        columns=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/odometry"))
    plot(parser.parse_args().root)
