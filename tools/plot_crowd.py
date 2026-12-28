"""Selection effects and timing of freely ordered energy transfers."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    report = load(root / "summary.json")
    effects = report["effects"]
    fig, (a, b, c) = panels(
        "Does a lookalike still gain energy in a crowd?",
        (
            "Paid to the tested neighbor",
            "What changed for the observer?",
            "First payment to that neighbor",
        ),
        width=15.45,
        height=5.64,
        bottom=0.27,
        left=0.063,
        space=0.32,
    )
    for ax in (a, b, c):
        ax.axhline(0, color=GRAY, lw=1)
    for i, (place, label, color, shape) in enumerate(
        (
            ("one", "One related marking", TEAL, "o"),
            ("four", "Four related markings", ORANGE, "s"),
        )
    ):
        offset = (i - 0.5) * 0.36
        for j, scene in enumerate(("intact", "foreign", "blank", "double")):
            row = effects[f"{scene}_{place}"]["take"]
            dots(
                a,
                j + offset,
                row["differences"],
                color,
                shape,
                label=label if j == 0 else None,
                spread=0.08,
            )
        e = effects[f"intact_{place}"]
        for j, key in enumerate(("loss", "benefit", "net")):
            dots(b, j + offset, e[key]["differences"], color, shape, spread=0.08)
        for j, key in enumerate(("before", "same", "after", "none")):
            dots(
                c,
                j + offset,
                100 * np.array(e[key]["differences"]),
                color,
                shape,
                spread=0.08,
            )
    a.set(
        xticks=range(4),
        xticklabels=[
            "Original",
            "Other\nreference",
            "Visual\nblank",
            "Double\nmutation",
        ],
        ylabel="Extra energy paid in 256 ticks",
        xlim=(-0.56, 3.56),
    )
    b.set(
        xticks=range(3),
        xticklabels=["Paid to all", "Received", "Net"],
        ylabel="Change in energy over 256 ticks",
        xlim=(-0.56, 2.56),
    )
    c.set(
        xticks=range(4),
        xticklabels=[
            "Before\nfirst gain",
            "Same\ntick",
            "After\nfirst gain",
            "Never\npaid",
        ],
        ylabel="Change in share of lives (points)",
        xlim=(-0.56, 3.56),
    )
    for ax in (a, b, c):
        ax.tick_params(axis="x", labelsize=9.5)
    finish(
        fig,
        root / "crowd.png",
        "All differences compare selected and neutral descendants. Open points show five trained observers. Filled points show means. The center and right panels use the original reference.",
        legend=a,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/crowd"))
    plot(p.parse_args().root)
