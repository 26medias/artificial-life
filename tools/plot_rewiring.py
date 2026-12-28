"""Plot private sensory learning, recalibration and transplantation."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels


def plot(root):
    data = load(root / "summary.json")
    estimates = data["summary"]["estimates"]
    times = data["settings"]["design"]["times"]
    fig, (initial, update, donor) = panels(
        "Can a body learn how its senses fit together?",
        (
            "Learn from simultaneous scenes",
            "Reorder the smell channels",
            "Borrow another body's weights",
        ),
        width=16,
        height=5.42,
        left=0.065,
        bottom=0.257,
        space=0.25,
    )

    def values(name):
        row = estimates[name + ".correct"]
        return 100 * np.array(row["mean"]), 100 * np.array(row["percentiles"]).T

    x = np.arange(len(times))
    for ax in (initial, update, donor):
        ax.set(ylim=(47, 72.5), yticks=range(50, 71, 5))
        ax.grid(axis="x", visible=False)
        ax.axhline(50, lw=1.2, ls=":", color=GRAY)

    def line(ax, k, color, label, marker):
        y, (lo, hi) = values(k)
        ax.fill_between(x, lo, hi, color=color, lw=0, alpha=0.19)
        ax.plot(x, y, color=color, marker=marker, ms=5, lw=2, label=label)

    line(initial, "slow.paired", TEAL, "Simultaneous", "o")
    line(initial, "slow.swapped", ORANGE, "Mismatched timing", "s")
    line(update, "slow.changed", TEAL, "Rate 0.1", "o")
    line(update, "fast.changed", BLUE, "Rate 0.5", "^")
    for ax, label in [
        (initial, "Scenes before the test"),
        (update, "Scenes since the change"),
    ]:
        ax.set(xticks=x, xticklabels=times, xlabel=label)
        ax.legend(loc="upper left", frameon=False, fontsize=9.4)
    initial.set_ylabel("Correct effect from smell (%)")

    y, (lo, hi) = values("controls")
    own, (low, high) = values("slow.paired")
    for i, (p, bottom, h, c) in enumerate(
        (
            (own[-1], low[-1], high[-1], TEAL),
            (y[1], lo[1], hi[1], ORANGE),
            (y[2], lo[2], hi[2], BLUE),
        )
    ):
        donor.vlines(i, 50, p, lw=1.6, color=c)
        donor.errorbar(
            i, p, yerr=[[p - bottom], [h - p]], capsize=5, lw=2.1, color=c, fmt="o"
        )
        donor.text(i, h + 0.85, f"{p:.1f}%", ha="center", weight="bold", color=c)
    donor.set(
        xticks=(0, 1, 2),
        xlim=(-0.45, 2.45),
        xticklabels=("Own", "Donor", "Donor with\nmatched wiring"),
    )
    finish(
        fig,
        root / "rewiring.png",
        "8,192 lives, each tested with two unfamiliar materials. The first two panels use equal spacing between checkpoints. Bands and bars show 95% intervals over 64 batches.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/rewiring"))
    plot(**vars(parser.parse_args()))
