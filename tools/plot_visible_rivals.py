"""Separate the optical effects of neighbors from the cost of sharing food."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, paired_row, panels


def plot(root):
    data = load(root / "summary.json")
    fig, axes = panels(
        "What changes when a solitary learner has neighbors?",
        (
            "Seeing the competition",
            "Blocking and reflecting light",
            "Sharing a finite supply",
        ),
        width=17.6,
        height=5.9,
        left=0.085,
        space=0.48,
        bottom=0.235,
    )
    comparisons = (
        (
            ("shared.visible-transparent", "Shared"),
            ("private.visible-transparent", "Private"),
            ("interaction", "Difference"),
        ),
        (
            ("shared.dark-transparent", "Blocking"),
            ("shared.visible-dark", "Reflection"),
        ),
        (
            ("shared-private.visible", "Visible"),
            ("shared-private.dark", "Dark"),
            ("shared-private.transparent", "Transparent"),
        ),
    )
    for ax, items, label in zip(
        axes,
        comparisons,
        (
            "Visible minus transparent",
            "Two changes with shared supply",
            "Shared minus private supply",
        ),
        strict=True,
    ):
        y = 3 * (len(items) - 1)
        ax.set(ylim=(-1.45, y + 1.45), xlabel=label + " (steps)")
        ax.set_yticks([y - 3 * i for i in range(len(items))], [s for _, s in items])
        ax.axvline(0, ls="--", lw=1, color=GRAY)
        for i, (key, _) in enumerate(items):
            if i:
                ax.axhline(y - 3 * i + 1.5, color="#c5d2d2", lw=0.8)
            for offset, policy, title, color, marker in (
                (0.81, "buffered", "Buffered", TEAL, "o"),
                (0, "instant", "Instant", BLUE, "s"),
                (-0.81, "unfelt", "Unfelt", ORANGE, "^"),
            ):
                paired_row(
                    ax,
                    data,
                    f"{policy}.{key}.decisions",
                    y - 3 * i + offset,
                    color,
                    marker=marker,
                    label=title if i == 0 else None,
                )
    finish(
        fig,
        root / "visible-rivals.png",
        "Life includes the fatal decision. Blocking compares dark and transparent bodies. Reflection compares visible and dark bodies. Open circles show follow-up fits. Lines show paired 95% intervals.",
        legend=axes[0],
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/visible-rivals"))
    plot(parser.parse_args().root)
