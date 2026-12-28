"""Compare first encounters and repeated feeding during continuous movement."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, (found, fed, stable) = panels(
        "Can a body that finds both nutrients keep returning?",
        ("Ever reached both", "Lower store", "Stable minus translated sensing"),
        width=17.6,
        height=6.05,
        bottom=0.225,
        left=0.057,
        space=0.41,
    )
    end = np.arange(1, 9) * 96
    conditions = (
        ("plane.disturbed", "Plane, disturbed", TEAL, "o"),
        ("plane.steady", "Plane, steady", ORANGE, "s"),
        ("volume.disturbed", "Volume, disturbed", BLUE, "^"),
        ("volume.steady", "Volume, steady", VIOLET, "v"),
    )
    for ax, metric in ((found, "found"), (fed, "reserve")):
        for key, label, color, marker in conditions:
            row = data["estimates"][f"{key}.own.{metric}"]
            ax.plot(
                end,
                np.array(row["mean"]) * 100,
                marker=marker,
                color=color,
                lw=1.7,
                ms=5,
                label=label,
            )
        ax.set(
            xticks=end,
            xlabel="End of 96-move interval",
            ylim=(0, 103 if metric == "found" else None),
        )
    found.set_ylabel("Individuals (%)")
    fed.set_ylabel("Remaining capacity (%)")
    fed.axvline(384, color=GRAY, lw=1, ls="--")
    stable.axvline(0, lw=1.2, color=GRAY)
    stable.set_yticks(range(3, -1, -1), [v[1].replace(", ", "\n") for v in conditions])
    stable.set(ylim=(-0.58, 3.58), xlabel="Moves 385–768 (percentage points)")
    for i, (key, _, color, marker) in enumerate(conditions):
        paired_row(
            stable,
            data,
            f"{key}.own-translated.late_reserve",
            3 - i,
            color,
            marker=marker,
            scale=100,
        )
    finish(
        fig,
        root / "wayfinding.png",
        f"Translation moves the field before each reading and leaves the sources in place. Open circles show {data['units']} follow-up fits. Filled symbols and lines show mean effects on the lower store and paired 95% intervals.",
        legend=found,
        columns=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/wayfinding"))
    plot(parser.parse_args().root)
