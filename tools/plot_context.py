"""The cost of splitting a place into several private memories."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, axes = panels(
        "When a memory of the last move helps",
        (
            "Reached the needed nutrient",
            "Matched to another site",
            "Actions with a known outcome",
        ),
        width=17,
        height=6.55,
        left=0.105,
        space=0.49,
        bottom=0.21,
    )
    groups = (
        ("plane.repeated", "Plane · four"),
        ("volume.repeated", "Volume · four"),
        ("network.repeated", "Network · four"),
        ("plane.distinct", "Plane · distinct"),
    )
    variants = (
        (0.81, "32.current", "Current · 32 slots", TEAL, "o"),
        (0, "32.arrival", "Arrival · 32 slots", ORANGE, "s"),
        (-0.81, "200.arrival", "Arrival · 200 slots", BLUE, "^"),
    )
    for ax, metric, label in zip(
        axes,
        ("plan.success", "wrong", "support"),
        (
            "Refilled in six moves (%)",
            "All exploration readings (%)",
            "At the first choice after need (%)",
        ),
        strict=True,
    ):
        ax.set(
            ylim=(-1.5, 10.5), xlim=(-4, 104), xticks=[0, 25, 50, 75, 100], xlabel=label
        )
        ax.set_yticks((9, 6, 3, 0), [name for _, name in groups])
        for y in (7.5, 4.5, 1.5):
            ax.axhline(y, color="#96a9a8" if y == 1.5 else "#dbe3e4", lw=0.9)
        for i, (base, _) in enumerate(groups):
            for shift, arm, name, color, marker in variants:
                paired_row(
                    ax,
                    data,
                    f"{base}.{arm}.{metric}",
                    9 - 3 * i + shift,
                    color,
                    scale=100,
                    marker=marker,
                    label=name if i == 0 else None,
                )
    finish(
        fig,
        root / "context.png",
        "Four textures can repeat across sites. Arrival adds the previous reading and command to the key. Open circles show 12 fits. Filled symbols and lines show means and paired 95% intervals.",
        legend=axes[0],
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/context"))
    plot(parser.parse_args().root)
