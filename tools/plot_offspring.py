"""Compare lives from the same donor under changes to learning and habitat."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels

SETTINGS = ("anchor", "scarce", "enough", "stride", "flow", "anchor3")
LABELS = (
    "Anchored, 30%",
    "Anchored, 25%",
    "Anchored, 50%",
    "Moving, 30%",
    "Food moves, 30%",
    "Anchored 3D, 30%",
)


def plot(root):
    data = load(root / "gardens" / "summary.json")
    cpu = load(root / "cpu" / "reference.json")
    estimates = data["estimates"]
    fig, (lives, change, replay) = panels(
        "A newborn on fresh ground",
        (
            "One donor, five learning rates",
            "Gain from the inherited rate",
            "Two sets of new lives",
        ),
        width=16.9,
        height=5.7,
        left=0.095,
        bottom=0.245,
        space=0.53,
    )
    lives.set_yticks(range(5), ("Reversed", "Marker", "One", "Inherited", "Zero"))
    lives.set(xlim=(0, 110), xlabel="Steps survived (of 192)", ylim=(-0.6, 4.6))
    for i, key in enumerate(("reverse", "marker", "unit", "inherited", "zero")):
        stats = estimates[f"immediate.anchor.active.{key}.lifetime"]
        color = TEAL if key == "inherited" else GRAY
        lives.barh(i, stats["mean"][0], height=0.44, color=color, alpha=0.22)
        lives.hlines(i, *stats["percentiles"][0], color=color, lw=2)
        lives.scatter(stats["mean"][0], i, color=color, s=40, zorder=4)
    y = np.arange(len(SETTINGS))[::-1]
    change.set_yticks(y, LABELS)
    change.axvline(0, ls="--", color=GRAY, lw=1)
    change.set(xlabel="Steps gained vs zero", ylim=(-0.55, 5.55))
    for row, setting in zip(y, SETTINGS, strict=True):
        for offset, key, color, marker in (
            (0.11, "immediate", TEAL, "o"),
            (-0.11, "latent", BLUE, "s"),
        ):
            item = estimates[f"{key}.{setting}.active.inherited-zero.lifetime"]
            change.hlines(row + offset, *item["percentiles"][0], color=color, lw=2)
            change.scatter(
                item["mean"][0],
                row + offset,
                color=color,
                marker=marker,
                s=40,
                zorder=4,
                label=key.capitalize() if setting == "anchor" else None,
            )
    low, high = -20, 10
    replay.plot([low, high], [low, high], lw=1, color=GRAY, ls=":")
    replay.axvline(0, ls="--", color=GRAY, lw=1)
    replay.axhline(0, ls="--", color=GRAY, lw=1)
    replay.set(
        xlim=(low, high),
        ylim=(low, high),
        xlabel="Steps gained on GPU",
        ylabel="Steps gained on CPU",
    )

    def gains(report):
        i = len(report["development"])
        return np.asarray(
            report["fits"]["immediate.anchor.active.inherited-zero.lifetime"]
        )[i:, 0]

    replay.scatter(
        gains(data),
        gains(cpu),
        s=40,
        facecolors="white",
        edgecolors=ORANGE,
        lw=1.6,
        zorder=4,
    )
    finish(
        fig,
        root / "offspring.png",
        "Left and right use the immediate controller, anchored at 30%. Each open circle is one of the 11 follow-up fits. Intervals resample these fits. Only surviving populations provide donors.",
        legend=change,
        columns=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/offspring"))
    plot(parser.parse_args().root)
