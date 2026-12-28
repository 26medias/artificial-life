"""The timing of a learner's departures from its preferred routes."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "evaluation" / "summary.json")
    fig, (course, timing, fixed) = panels(
        "When does it help to leave a familiar route?",
        (
            "Plane with distinct textures",
            "Own timing minus reassigned",
            "Own timing minus best fixed rate",
        ),
        width=17.8,
        height=6.15,
        bottom=0.235,
        left=0.058,
        space=0.48,
    )
    end = np.arange(1, 9) * 96
    for key, label, color, marker in (
        ("own", "Learned", TEAL, "o"),
        ("shift", "Reassigned", BLUE, "s"),
        ("p0", "Planner", ORANGE, "^"),
        ("p32", "Uniform", GRAY, "v"),
    ):
        y = data["estimates"][f"plane.distinct.{key}.reserve"]["mean"]
        course.plot(
            end,
            np.array(y) * 100,
            color=color,
            marker=marker,
            label=label,
            lw=1.7,
            ms=5,
        )
    course.set(
        xticks=end,
        xlabel="End of 96-move interval",
        ylabel="Lower store (% of capacity)",
        ylim=(0, None),
    )
    course.axvline(384, color=GRAY, lw=1, ls="--")
    labels = (
        "Plane, distinct",
        "All",
        "Plane",
        "Volume",
        "Network",
        "Distinct",
        "Twelve",
        "Four",
    )
    groups = (
        "plane.distinct",
        "all",
        "plane",
        "volume",
        "network",
        "distinct",
        "intermediate",
        "repeated",
    )
    for ax, control in ((timing, "shift"), (fixed, "best")):
        ax.set_yticks(range(7, -1, -1), labels)
        ax.set(ylim=(-0.6, 7.6), xlabel="Moves 385–768 (percentage points)")
        ax.axvline(0, color=GRAY, lw=1.2)
        for y in (2.5, 5.5, 6.5):
            ax.axhline(y, color=GRAY, lw=0.6)
        for row, group in enumerate(groups):
            paired_row(
                ax,
                data,
                group + ".own-" + control + ".late_reserve",
                7 - row,
                TEAL if row < 2 else BLUE,
                scale=100,
            )
    finish(
        fig,
        root / "exploration.png",
        f"The best fixed rate uses the outcomes in each comparison. Open circles show {data['units']} follow-up fits. Filled dots and lines show mean differences in the lower store and paired 95% intervals.",
        legend=course,
        columns=4,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/exploration"))
    plot(parser.parse_args().root)
