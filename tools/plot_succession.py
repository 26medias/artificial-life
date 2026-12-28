"""Show founder mixtures, remaining families and survival through population turnover."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    base = data["main"]["means"]["ordinary"]
    ticks = np.array([0, *data["schedule"]])
    fig, (left, mid, right) = panels(
        "Can an early advantage outlast the founders?",
        (
            "How many bodies remain?",
            "Time with a living population",
            "Who remains in mixed worlds?",
        ),
        height=5.7,
        width=15.6,
        left=0.058,
        bottom=0.255,
        space=0.34,
    )
    for j, (key, label, color, marker) in enumerate(
        (
            ("both", "Vision and ground", TEAL, "o"),
            ("ground", "Ground only", BLUE, "s"),
            ("mixed", "Mixed", ORANGE, "^"),
        )
    ):
        left.plot(
            ticks, [14, *base[key]["size"]], lw=2, marker=marker, c=color, label=label
        )
        dots(
            mid,
            j,
            [r["ordinary"][key]["duration"][-1] for r in data["fits"][1:]],
            color,
            marker,
            spread=0.13,
        )
    left.set(
        xticks=[0, 384, 768, 1536, 2304],
        xlim=(-60, 2364),
        ylim=(0, 25),
        yticks=[0, 6, 12, 18, 24],
        xlabel="Tick",
        ylabel="Mean census including extinctions",
    )
    mid.set(
        ylim=(880, 1740),
        xlim=(-0.48, 2.48),
        xticks=[0, 1, 2],
        xticklabels=["Both senses", "Ground only", "Mixed"],
        ylabel="Mean occupied ticks out of 2,304",
    )
    mid.grid(axis="x", visible=False)
    bottom = np.zeros(len(ticks))
    for key, label, color in (
        ("tag_only", "Sighted only", TEAL),
        ("other_only", "Ground only", BLUE),
        ("both_present", "Both types", ORANGE),
    ):
        heights = np.array([float(key == "both_present"), *base["mixed"][key]]) * 100
        right.bar(
            np.arange(len(ticks)),
            heights,
            bottom=bottom,
            color=color,
            label=label,
            width=0.73,
            edgecolor="none",
        )
        bottom += heights
    right.bar(
        np.arange(len(ticks)), 100 - bottom, bottom=bottom, color="#e2e7e8", width=0.73
    )
    right.text(4.5, 74, "Extinct", ha="center", va="center", color=GRAY, weight="bold")
    right.text(
        1,
        50,
        "Both types",
        ha="center",
        va="center",
        color="white",
        weight="bold",
        rotation=90,
    )
    right.set(
        ylim=(0, 100),
        xticks=np.arange(len(ticks)),
        xticklabels=[str(x) for x in ticks],
        ylabel="Fraction of worlds (%)",
        xlabel="Tick",
    )
    right.grid(visible=False)
    finish(
        fig,
        root / "succession.png",
        "Original intake rule. Open circles show seven independent pairs of controllers. In the right panel green and blue each indicate one surviving type. The pilot pair is excluded.",
        legend=left,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/succession"))
    plot(**vars(p.parse_args()))
