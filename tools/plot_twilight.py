"""Show what a moving body can learn from the scenes it samples."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    rows = data["fits"][1:]
    delta = data["main"]["contrasts"]["estimates"]
    fig, (movement, probe, changes) = panels(
        "What can a moving body learn about its own senses?",
        (
            "Move through darkness",
            "Test on unfamiliar materials",
            "Benefit of the acquired map",
        ),
        width=16.5,
        height=5.7,
        left=0.058,
        bottom=0.285,
        space=0.34,
    )
    for ax, baseline in ((movement, 0), (probe, 50)):
        ax.axhline(baseline, lw=1.2, color=GRAY, ls=":")
        ax.grid(axis="x", visible=False)
    names = (
        ("paired", "Own", TEAL),
        ("donor", "Donor", BLUE),
        ("zero", "Zero", GRAY),
        ("reconnected", "Rewire", ORANGE),
        ("shifted", "Shift", ORANGE),
    )
    for i, (k, _, color) in enumerate(names):
        dots(movement, i, [r[f"ordinary.{k}.net"][1] for r in rows], color, spread=0.1)
        dots(probe, i, [r[f"transfer.{k}"][0] * 100 for r in rows], color, spread=0.1)
    for ax in (movement, probe):
        ax.set(
            xticks=np.arange(5),
            xticklabels=[p[1] for p in names],
            xlim=(-0.45, 4.45),
            xlabel="Projection at the switch",
        )
    movement.set(
        ylabel="Net over 48 ticks", ylim=(-0.21, 0.21), yticks=[-0.2, -0.1, 0, 0.1, 0.2]
    )
    probe.set(
        ylabel="Correct effect (%)", ylim=(47, 61), yticks=[48, 50, 52, 54, 56, 58, 60]
    )
    cases = (
        ("brief", "Short trail"),
        ("ordinary", "Standard"),
        ("current", "One frame"),
        ("small", "Small body"),
        ("fast", "Faster update"),
        ("drift", "Drift only"),
        ("reversal", "Reverse effects"),
    )
    changes.grid(axis="y", visible=False)
    changes.axvline(0, color=GRAY, ls=":", lw=1.2)
    for i, (k, _) in enumerate(cases):
        row = delta[f"{k}.minus_zero.net"]
        x = row["mean"][1]
        low, high = row["percentiles"][1]
        c = TEAL if x > 0 else ORANGE
        changes.hlines(i, 0, x, color=c, lw=1.6, alpha=0.65)
        changes.errorbar(
            x, i, xerr=[[x - low], [high - x]], fmt="o", color=c, lw=2, capsize=4, ms=5
        )
    changes.set(
        xlim=(-0.72, 0.32),
        yticks=np.arange(len(cases)),
        yticklabels=[p[1] for p in cases],
        ylim=(len(cases) - 0.5, -0.5),
        xticks=[-0.6, -0.4, -0.2, 0, 0.2],
        xlabel="Net with own map − net with zero map",
    )
    finish(
        fig,
        root / "twilight.png",
        "Open circles show seven motors, each tested in 2,048 lives. Donor weights are matched to the recipient's wiring. The shifted control pairs views and odors 24 ticks apart. Bars give 95% intervals.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/twilight"))
    plot(**vars(parser.parse_args()))
