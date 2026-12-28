"""Compare two sensory histories on identical scenes and held-out trajectories."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")

    def values(key):
        return np.array([row[key] for row in data["fits"]])

    fig, (left, center, right) = panels(
        "Can a body anticipate touch from images alone?",
        ("Unseen scenes", "Same final panorama", "Forecast calibration"),
        width=15.8,
        height=5.6,
        left=0.06,
        bottom=0.24,
        space=0.36,
    )
    right.plot([0, 1], [0, 1], ls="--", c=GRAY, lw=1.1)
    for arm, label, color, marker, shift in (
        ("history", "Four images", TEAL, "o", -0.1),
        ("snapshot", "Last image", BLUE, "s", 0.1),
    ):
        for j, case in enumerate(("ordinary", "more_rays", "larger_body")):
            dots(
                left,
                j + shift,
                values(f"{case}.{arm}.binary"),
                color,
                marker,
                label=label if not j else None,
                spread=0.055,
            )
        for j, motion in enumerate(("approach", "miss", "retreat")):
            dots(
                center,
                j + shift,
                values(f"clutter.{arm}.{motion}"),
                color,
                marker,
                spread=0.055,
            )
        for case, c in (("ordinary", color), ("larger_body", ORANGE)):
            if arm == "snapshot" and case != "ordinary":
                continue
            bins = [
                load(root / f"{k}.json.gz")["streams"][case][arm]["calibration"]
                for k in data["seeds"]
            ]
            rows = {key: np.sum([row[key] for row in bins], 0) for key in bins[0]}
            mask = rows["n"] > 0
            x, y = [rows[k][mask] / rows["n"][mask] for k in ("predicted_sum", "hits")]
            right.plot(
                x,
                y,
                color=c,
                lw=1.6,
                marker=marker,
                ms=5,
                ls="-" if case == "ordinary" else ":",
            )
    left.plot(
        [], [], c=ORANGE, lw=1.6, ls=":", marker="o", label="Four images, wider skin"
    )
    for ax in (left, center):
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.48, 2.48)
        ax.set_xticks([0, 1, 2])
    left.set(
        ylim=(0.2, 0.56),
        ylabel="Binary log loss, lower is better",
        xticklabels=["Original eye", "96 rays", "Wider skin"],
    )
    center.set(
        ylim=(0, 0.42),
        ylabel="Predicted probability of touch",
        xticklabels=["Approach", "Near miss", "Retreat"],
    )
    right.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Predicted probability of touch",
        ylabel="Observed fraction with contact",
    )
    finish(
        fig,
        root / "looming.png",
        "Open circles show eight fits on the same scenes. Only the approach ends in contact. Calibration pools predictions in bins of width 0.1. The dashed line marks perfect agreement.",
        legend=left,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/looming/evaluation"))
    plot(**vars(p.parse_args()))
