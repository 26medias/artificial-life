"""Compare evidence-order effects with accuracy under each of two rules."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from alife.experiments.evidence_order import ORDERS
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "order" / "summary.json")["summary"]
    fig, axes = panels(
        "Which cue matters when the clues disagree?",
        ("Speed training", "Mixed training", "Material training"),
        width=14.9,
        height=5.3,
        bottom=0.255,
        space=0.29,
    )
    for ax, category in zip(axes, ("calibrated", "variable", "material"), strict=True):
        ax.axhline(0, color=GRAY, lw=0.8, ls="--")
        for i, key in enumerate(ORDERS):
            for j, (metric, label, color, marker) in enumerate(
                (
                    ("material_crossed", "Material history", ORANGE, "s"),
                    ("motion_crossed", "Speed history", TEAL, "o"),
                    ("contrast", "Average", BLUE, "^"),
                )
            ):
                x = i + (j - 1) * 0.24
                values = [r[key][metric] for r in data[category]["records"]]
                dots(
                    ax,
                    x,
                    values,
                    color,
                    marker,
                    label=label if not i else None,
                    spread=0.06,
                )
        ax.set(
            xticks=range(4),
            xticklabels=["Original", "First", "Last", "Mixed"],
            ylim=(-1.12, 1.12),
            xlim=(-0.49, 3.49),
            xlabel="Position of A and B in the history",
        )
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Contact after predicted benefit − injury")
    finish(
        fig,
        root / "sequences.png",
        "Each point represents one fit on 1,024 new worlds. Each history is scored with its own contact law. An average above zero can hide a negative score on one law.",
        legend=axes[0],
        columns=2,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/motion"))
    plot(p.parse_args().root)
