"""Contrast withdrawal, survival and replay of early movements under pursuit."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels

METHODS = (("appearance", "Material"), ("speed", "Speed"))
REPORTS = (
    ("accurate", "Injury", TEAL, "o"),
    ("silent", "No effect", BLUE, "^"),
    ("opposite", "Gain", ORANGE, "s"),
)
SPEEDS = (0.085, 0.125)


def ordinary(root):
    data = load(root / "summary.json")
    fig, axes = panels(
        "Does moving away after an injury help?",
        ("During recovery", "Time alive after injury", "Alive at the end"),
        width=15.0,
        height=5.5,
        bottom=0.28,
        space=0.29,
    )
    axes[0].axhline(0, color=GRAY, lw=0.85, ls="--")
    for i, (method, _) in enumerate(METHODS):
        rows = [r["cases"] for r in data["records"] if r["family"] == method]
        for j, speed in enumerate(SPEEDS):
            for offset, (report, label, color, marker) in enumerate(REPORTS):
                key = f"{speed:g}-0.5"
                for ax, metric in zip(
                    axes, ("approach", "life", "survival"), strict=True
                ):
                    values = [r[key][report][metric] for r in rows]
                    dots(
                        ax,
                        2 * i + j + (offset - 1) * 0.235,
                        values,
                        color,
                        marker,
                        label=label if not i and not j else None,
                        spread=0.062,
                    )
    for ax in axes:
        ax.set(
            xticks=range(4),
            xticklabels=[
                f"{label}\n{speed:.3f}" for _, label in METHODS for speed in SPEEDS
            ],
            xlim=(-0.55, 3.55),
        )
        ax.grid(axis="x", visible=False)
        ax.axvline(1.5, lw=0.7, color=GRAY, alpha=0.6)
    axes[0].set(
        ylabel="Radial movement per tick, + toward partner", ylim=(-0.073, 0.073)
    )
    axes[1].set(ylabel="Ticks alive out of 89", ylim=(36, 92))
    axes[2].set(ylabel="Fraction alive", ylim=(-0.06, 1.06))
    finish(
        fig,
        root / "pursuit.png",
        "Each group identifies the training law and pursuer speed. Color indicates the reported effect of the first withdrawal. Each open point represents one fit on 512 worlds.",
        legend=axes[0],
        columns=3,
    )


def replay(root):
    data = load(root / "replay" / "summary.json")
    fig, (a, b, c) = panels(
        "What changes if we replay the first twelve moves?",
        ("Pursuer speed 0.085", "Pursuer speed 0.125", "Change the recovery time"),
        width=15.8,
        height=5.5,
        bottom=0.27,
        space=0.315,
    )
    reports = (("accurate", "Injury", TEAL, "o"), ("opposite", "Gain", ORANGE, "s"))
    for i, (method, _) in enumerate(METHODS):
        cases = [r["cases"] for r in data["records"] if r["family"] == method]
        for ax, speed in zip((a, b), SPEEDS, strict=True):
            key = f"{speed:g}-12"
            for j, (path, _, _, _) in enumerate(reports):
                x = 2 * i + j
                for h, (report, feedback, color, mark) in enumerate(reports):
                    values = [r[key]["values"][path][report]["life"] for r in cases]
                    dots(
                        ax,
                        x + (h - 0.5) * 0.34,
                        values,
                        color,
                        mark,
                        label=f"{feedback} reported" if not i and not j else None,
                        spread=0.095,
                    )
    for ax in (a, b):
        ax.set(
            xticks=range(4),
            xticklabels=[
                f"{label}\n{path} path"
                for _, label in METHODS
                for _, path, _, _ in reports
            ],
            xlim=(-0.55, 3.55),
            ylim=(36, 92),
            ylabel="Ticks alive out of 89",
        )
        ax.tick_params(axis="x", labelsize=9.7)
        ax.grid(axis="x", visible=False)
        ax.axvline(1.5, lw=0.7, color=GRAY, alpha=0.6)
    c.axhline(0, ls="--", color=GRAY, lw=0.85)
    delays = np.array([6, 12, 18, 24])
    for speed, color in zip(SPEEDS, (BLUE, VIOLET), strict=True):
        for i, (method, _) in enumerate(METHODS):
            y = [
                data["summary"][method][f"{speed:g}-{d}"]["mean"]["total"]
                for d in delays
            ]
            c.plot(
                delays,
                y,
                marker="os"[i],
                ls=("-", "--")[i],
                color=color,
                lw=1.8,
                ms=4.5,
            )
        c.text(
            12.6,
            y[1] + (0 if speed == SPEEDS[0] else -8),
            f"{speed:g}",
            color=color,
            weight="bold",
            size=9,
        )
    c.set(
        xticks=delays,
        ylim=(-37, 22),
        xlabel="Ticks between withdrawal and readiness",
        ylabel="Injury minus gain, ticks alive",
    )
    finish(
        fig,
        root / "playback.png",
        "Path labels identify the report that generated the movements. In the right panel, both bodies move freely. Solid lines show material training and dashed lines show speed training.",
        legend=a,
        columns=1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/pursuer"))
    args = p.parse_args()
    ordinary(args.root)
    replay(args.root)
