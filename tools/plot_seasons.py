"""Trace heritable retention and contrast it with a silent inheritance control."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    raw = load(root / "summary.json")
    fits = raw["fits"][1:]
    data = raw["main"]
    time = [0, *raw["ticks"]]
    fig, (left, mid, right) = panels(
        "Selection on two kinds of memory",
        (
            "Old contact weights",
            "Accumulated prediction scores",
            "Stable minus changing",
        ),
        width=15.9,
        height=5.5,
        left=0.063,
        bottom=0.25,
        space=0.34,
    )
    cases = ("stable", "reverse", "switch")
    for ax, trait in ((left, "records"), (mid, "scores")):
        for case, label, c, shape in zip(
            cases,
            ("Stable", "Signs reverse", "Predictive cue switches"),
            (TEAL, ORANGE, BLUE),
            ("o", "s", "D"),
            strict=True,
        ):
            for mode in ("active", "silent"):
                y = [0.5, *data["means"][f"{mode}.{case}"][trait]]
                if mode == "active":
                    ax.plot(time, y, color=c, lw=2, marker=shape, ms=4, label=label)
                else:
                    ax.plot(time, y, color=c, lw=1.2, ls="--", alpha=0.67)
        ax.set(
            xlim=(-28, 2080),
            xticks=[0, *time[3:]],
            ylim=(0.39, 0.62),
            xlabel="Elapsed ticks",
            ylabel="Mean inherited retention",
        )
    right.axhline(0, color=GRAY, lw=1)
    right.grid(axis="x", visible=False)
    for j, trait in enumerate(("records", "scores", "marker")):
        for i, (case, color, marker) in enumerate(
            (("reverse", ORANGE, "s"), ("switch", BLUE, "D"))
        ):

            def difference(row, mode, metric=trait, kind=case):
                return (
                    row[mode + ".stable"]["means"][metric][-1]
                    - row[f"{mode}.{kind}"]["means"][metric][-1]
                )

            y = np.array(
                [difference(row, "active") - difference(row, "silent") for row in fits]
            )
            dots(right, j + (i - 0.5) * 0.28, y, color, marker, spread=0.075)
    right.set(
        xlim=(-0.5, 2.5),
        xticks=range(3),
        xticklabels=["Contacts", "Scores", "Marker"],
        ylabel="Difference after control subtraction",
        xlabel="Last occupied census",
    )
    finish(
        fig,
        root / "seasons.png",
        "Dashed lines show inherited traits with expression held at one half. The right panel subtracts the corresponding dashed-line difference for each fitted controller. Filled symbols show means.",
        legend=left,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/seasons"))
    plot(**vars(p.parse_args()))
