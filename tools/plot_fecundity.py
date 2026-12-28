"""Separate resources provided for possible offspring from longevity."""

import argparse
from pathlib import Path

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels


def plot(root):
    estimates = load(root / "summary.json")["estimates"]
    fig, axes = panels(
        "Providing for offspring and staying alive",
        (
            "Extra transfers with learning",
            "Effect on the parent’s lifespan",
            "Credit for measured outflow",
        ),
        width=16.6,
        height=5.6,
        left=0.104,
        bottom=0.24,
        space=0.22,
    )
    metrics = ("learn-fixed.payments", "learn-fixed.lifetime", "adjust-learn.payments")
    units = (
        "Transfers gained vs fixed",
        "Steps gained vs fixed",
        "Transfers gained vs ordinary learner",
    )
    for i, ax in enumerate(axes):
        ax.axvline(0, color=GRAY, ls="--", lw=1.1)
        ax.set(xlabel=units[i], ylim=(-0.6, 5.6))
        ax.set_yticks(
            range(6),
            (
                "Alone, 50%",
                "Alone, 30%",
                "Alone, 25%",
                "Shared, 50%",
                "Shared, 30%",
                "Shared, 25%",
            ),
        )
        if i:
            ax.tick_params(labelleft=False)
        ax.axhline(2.5, color=GRAY, lw=0.65)
        for j, crowd in enumerate(("shared", "alone")):
            for k, supply in enumerate(("scarce", "usual", "enough")):
                row = 5 - (3 * j + k)
                if row == 4:
                    ax.axhspan(3.6, 4.4, color=TEAL, alpha=0.06)
                for offset, mode, color, marker in (
                    (0.13, "immediate", TEAL, "o"),
                    (-0.13, "latent", BLUE, "s"),
                ):
                    key = f"{mode}.{supply}.{crowd}."
                    item = estimates[key + metrics[i]]
                    ax.hlines(
                        row + offset, *item["percentiles"][0], color=color, lw=1.8
                    )
                    ax.scatter(
                        item["mean"][0],
                        row + offset,
                        marker=marker,
                        color=color,
                        s=38,
                        label=mode.capitalize() if row == 5 else None,
                        zorder=4,
                    )
                if i == 1:
                    item = estimates[
                        f"immediate.{supply}.{crowd}.keep_learn-keep_fixed.lifetime"
                    ]
                    ax.scatter(
                        item["mean"][0],
                        row + 0.13,
                        marker="D",
                        facecolors="white",
                        edgecolors=ORANGE,
                        s=29,
                        lw=1.35,
                        zorder=5,
                        label="Immediate, no payments" if row == 5 else None,
                    )
    finish(
        fig,
        root / "fecundity.png",
        "Each transfer costs five units from each reserve. Potential offspring leave the world. Lines give pointwise 95% intervals over nine follow-up fits. The shaded row marks the main setting.",
        legend=axes[1],
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/fecundity"))
    plot(parser.parse_args().root)
