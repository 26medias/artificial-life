"""Food intake and disk work, from one history to matched search populations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root, clip):
    main = load(root / "evaluation" / "summary.json")
    first = load(root / "first" / "summary.json")
    example = load(clip)["panels"][0]["frames"]
    fig, (path, extra, draws) = panels(
        "Selection made a useful push more reliable",
        (
            "One life on covered ground",
            "Food added along the same path",
            "Intake of newly sampled networks",
        ),
        width=16.5,
        height=5.8,
        left=0.055,
        right=0.982,
        bottom=0.225,
        space=0.30,
    )
    ticks = [x[0] for x in example]
    for i, color, label in [
        (0, TEAL, "Measured intake"),
        (1, GRAY, "Without disk work"),
    ]:
        path.plot(ticks, [x[1][i] for x in example], color=color, label=label, lw=2.5)
    path.axvline(19, ymax=0.72, ls=":", color=VIOLET, lw=1.2)
    path.text(23, 7, "First extra food\nat tick 19", color=VIOLET, fontsize=10)
    path.set(
        xlim=(0, 160),
        ylim=(-0.25, 14.25),
        xticks=range(0, 161, 40),
        xlabel="Tick",
        ylabel="Accumulated intake",
    )
    path.legend(loc="upper left", frameon=False, fontsize=10)
    conditions = [
        ("smooth", "Smooth", ORANGE),
        ("unselected", "Initial\ndraw", BLUE),
        ("rough", "Rough", TEAL),
        ("invisible", "Disk\nhidden", VIOLET),
        ("blank", "No ground\nreadings", GRAY),
    ]
    for i, (key, _, color) in enumerate(conditions):
        y = [v[key]["means"]["benefit"] for v in main["fits"].values()]
        dots(extra, i, y, color, spread=0.20)
        extra.text(
            i,
            max(y) + 0.43,
            "<0.01" if np.mean(y) < 0.005 else f"{np.mean(y):.2f}",
            ha="center",
            color=color,
            weight="bold",
            fontsize=9,
        )
    extra.grid(axis="x", visible=False)
    extra.axvline(2.51, color=GRAY, lw=1, ls=":")
    extra.set_xticks(range(len(conditions)), [x[1] for x in conditions], fontsize=9.3)
    extra.set(
        xlim=(-0.5, 4.5), ylim=(-0.5, 11.9), ylabel="Extra intake from disk motion"
    )
    for x, label in ((0.30, "Training"), (0.80, "Sensory tests")):
        extra.text(x, -0.205, label, transform=extra.transAxes, ha="center", color=GRAY)
    for key, color, label in (
        ("rough", TEAL, "Rough training"),
        ("smooth", ORANGE, "Smooth training"),
        ("initial", BLUE, "Before selection"),
    ):
        perf = np.sort(
            np.asarray(
                [r["by_candidate"][key + ".intake"] for r in first["fits"].values()]
            ).ravel()
        )
        values = np.r_[0, perf, 15]
        fraction = np.r_[np.linspace(100, 0, len(perf) + 1), 0]
        draws.step(values, fraction, color=color, lw=2.3, label=label, where="post")
    draws.set(
        xlim=(0, 14.5),
        ylim=(-3, 104),
        xticks=range(0, 15, 2),
        xlabel="Mean intake over 32 worlds",
        ylabel="Draws reaching that amount (%)",
    )
    draws.legend(frameon=False, loc="center", bbox_to_anchor=(0.59, 0.67), fontsize=10)
    finish(
        fig,
        root / "abrasion.png",
        "All tests used a rough disk. Left shows one extra life. Middle shows eight paired searches. Right shows 512 fresh networks per distribution, with common random draws.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/abrasion"))
    parser.add_argument(
        "--clip", type=Path, default=Path("docs/records/surface-disk.json")
    )
    args = parser.parse_args()
    plot(args.root, args.clip)
