"""Plot the two selected habits and a separate check on the other actors."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from alife.experiments.passing import OFFSETS, SELECTED, score
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels


def signed(row, measure):
    """Undo the per-actor orientation so the horizontal axis is physical."""
    series = row["curves"]
    key = "intact.0.120.injury." + measure
    first, second = ("opposite", "same") if row["sign"] > 0 else ("same", "opposite")
    scale = row["sign"] if measure == "turn" else 1
    left = np.array(series[f"{key}.{first}"][::-1]) * scale
    center = row["direct"]["0.120"]["injury." + measure]
    right = np.array(series[f"{key}.{second}"]) * scale
    return np.r_[left, center, right]


def plot(root):
    study = load(root / "summary.json")
    observations = {
        seed: score(load(root / f"history-{seed}.json.gz")["observed"])
        for seed in study["seeds"]
    }
    fig, (left, middle, right) = panels(
        "A successful dodge can cause a collision",
        (
            "The first movement",
            "Contact within 14 ticks",
            "Other six actors, both sides",
        ),
        width=15.8,
        height=5.5,
        bottom=0.25,
        left=0.064,
        space=0.35,
    )
    distance = np.array(OFFSETS)
    x = np.r_[-distance[::-1], 0, distance]
    for ax, name, weight in ((left, "turn", 1), (middle, "hit", 100)):
        ax.axvspan(-0.2, 0.2, color="#f2eee6", zorder=-2)
        ax.axvline(0, color=GRAY, linewidth=0.8)
        for seed, color, marker in zip(
            SELECTED, (TEAL, ORANGE), ("o", "s"), strict=True
        ):
            ax.plot(
                x,
                weight * signed(observations[seed], name),
                color=color,
                marker=marker,
                ms=4,
                lw=2,
                label=str(seed),
            )
        other = np.mean(
            [
                signed(row, name)
                for seed, row in observations.items()
                if seed not in SELECTED
            ],
            axis=0,
        )
        ax.plot(
            x,
            other * weight,
            color=BLUE,
            marker="^",
            ls="--",
            ms=4,
            lw=2,
            label="Other six",
        )
        ax.set(
            xlabel="Signed passing distance at rest",
            xlim=(-0.34, 0.34),
            xticks=[-0.32, -0.2, 0, 0.2, 0.32],
        )
    left.set(
        ylabel="Expected sideways step", ylim=(-1, 1), yticks=[-1, -0.5, 0, 0.5, 1]
    )
    middle.set(ylabel="Injury (%)", ylim=(-4, 104))
    control = study["other"]["means"]["history"]
    right.axvspan(0, 0.2, color="#f2eee6", zorder=-2)
    for arm, color, marker, label in (
        ("intact", BLUE, "^", "Actual preview"),
        ("mirrored", ORANGE, "s", "Opposite preview"),
        ("blank", GRAY, "o", "Blank preview"),
    ):
        right.plot(
            distance,
            100 * np.array(control[f"{arm}.0.120.injury.hit.mean"]),
            color=color,
            marker=marker,
            lw=2,
            ms=5,
            label=label,
        )
    right.set(
        xlim=(0.065, 0.335),
        xticks=[0.08, 0.14, 0.2, 0.26, 0.32],
        xlabel="Unsigned passing distance at rest",
        ylabel="Injury (%)",
    )
    right.legend(frameon=False, fontsize=9.3, loc="upper right")
    finish(
        fig,
        root / "passing.png",
        "Shading marks paths that hit a resting body. All panels follow one injury. The surface moves at .12 per tick. The two highlighted actors were selected before this test.",
        legend=left,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/passing"))
    plot(**vars(parser.parse_args()))
