"""Link learned sensory comparisons to movement and free encounters."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels

ORDER = ("optical", "coupled", "calibrated", "variable", "material")


def plot(root, out):
    data = load(root / "summary.json")
    designs = [d for d in ORDER if d in data["conditions"]]
    groups = {d: [r for r in data["records"] if r["design"] == d] for d in designs}
    fig, (a, b, c) = panels(
        "Which feature predicts the next injury?",
        ("One exposure", "A different returning surface", "Free movement for 96 ticks"),
        width=15.7,
        height=5.6,
        bottom=0.29,
        space=0.3,
    )
    for ax in (a, b, c):
        ax.axhline(0, ls="--", color=GRAY, lw=0.9)
    for j, d in enumerate(designs):
        fits = groups[d]
        for i, (metric, color, marker, label) in enumerate(
            (("speed", TEAL, "o", "Speed"), ("appearance", VIOLET, "s", "Material"))
        ):
            values = [
                r["single"]["intact"]["scores"]["contact"][metric]["mean"] for r in fits
            ]
            dots(
                a,
                j + (i - 0.5) * 0.34,
                values,
                color,
                marker,
                label=label if j == 0 else None,
                spread=0.1,
            )
            free = [r["free"]["speed" if i == 0 else "material"]["net"] for r in fits]
            dots(c, j + (i - 0.5) * 0.34, free, color, marker, spread=0.1)
    for ax in (a, c):
        ax.set(
            xticks=range(len(designs)),
            xticklabels=[d.capitalize() for d in designs],
            xlim=(-0.5, len(designs) - 0.5),
        )
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=9)
        for title in ax.get_xticklabels():
            title.set_rotation(20)
            title.set_ha("right")
    a.set(ylabel="Signed difference in contact probability", ylim=(-1.08, 1.08))
    grid = np.array(data["grid"])
    for label, color, style in (
        ("after_gain", BLUE, "-"),
        ("after_harm", ORANGE, "--"),
    ):
        y = [
            [
                r["single"]["intact"]["sweep"]["fast"][str(x)]["radial"][label]
                for x in grid
            ]
            for r in groups["calibrated"]
        ]
        b.plot(
            grid,
            np.mean(y, 0),
            color=color,
            lw=2,
            ls=style,
            marker="o",
            ms=3,
            label="After benefit" if label == "after_gain" else "After injury",
        )
    b.axvspan(-0.155, 0, color=GRAY, alpha=0.08)
    b.set(
        xlabel="Signed speed of the new surface",
        ylabel="Initial propulsion toward surface",
        ylim=(-1.08, 1.08),
        xlim=(-0.14, 0.17),
        xticks=[-0.125, 0, 0.075, 0.135],
    )
    b.legend(frameon=False, loc="lower left", fontsize=9.4)
    c.set_ylabel("Net units per life")
    finish(
        fig,
        out / "movement.png",
        "Center uses calibrated policies after a fast contact. Shading marks motion away. Colors in the outer panels show the matched feature at left and the test world's consequence rule at right.",
        legend=a,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/motion/evaluation"))
    p.add_argument("--out", type=Path, default=Path("results/motion"))
    a = p.parse_args()
    plot(a.root, a.out)
