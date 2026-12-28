"""Show the paired price intervention separately from the motor controls."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    report = load(root / "summary.json")
    fig, (pairs, time, parts) = panels(
        "What changes when moving at night is free?",
        (
            "Change in price for both lineages",
            "Across eight nights",
            "Use one part of the linked policy",
        ),
        width=16.0,
        height=5.8,
        left=0.063,
        space=0.29,
        bottom=0.26,
    )
    fits = [report["fits"][str(seed)]["metrics"] for seed in report["starts"][1:]]
    shares = {
        k: 50 * (1 + np.asarray([f[k]["advantage"] for f in fits]))
        for k in ("full", "free", "activity", "direction")
    }
    for ax in (pairs, time, parts):
        ax.axhline(50, lw=1.15, color=GRAY, ls=":")
        ax.set_ylim(43.9, 53.1)
        ax.grid(axis="x", visible=False)
    offset = np.linspace(-0.085, 0.085, len(fits))
    for shift, before, after in zip(
        offset, shares["full"][:, -1], shares["free"][:, -1], strict=True
    ):
        pairs.plot([shift, 1 + shift], [before, after], color=GRAY, alpha=0.55, lw=1.35)
    for j, (k, color, label) in enumerate(
        (("full", ORANGE, "Usual cost"), ("free", TEAL, "Free at night"))
    ):
        v = shares[k]
        pairs.scatter(
            j + offset, v[:, -1], edgecolor=color, facecolor="white", s=26, zorder=3
        )
        pairs.scatter(j, v[:, -1].mean(), color=color, s=62, zorder=4)
        x = np.arange(len(report["ticks"]))
        low, high = 50 * (
            1
            + np.asarray(
                report["intervals"]["estimates"][k + ".advantage"]["percentiles"]
            ).T
        )
        time.fill_between(x, low, high, color=color, alpha=0.15, lw=0)
        time.plot(x, v.mean(0), color=color, lw=2.3, marker="o", ms=5, label=label)
    pairs.set(
        xticks=[0, 1],
        xticklabels=["Usual cost", "Free"],
        xlim=(-0.28, 1.28),
        xlabel="Price per step at night",
        ylabel="First lineage’s share of time lived (%)",
    )
    time.set(
        xticks=x,
        xticklabels=report["ticks"],
        xlabel="Census tick (log scale)",
        xlim=(-0.22, 4.22),
    )
    time.legend(
        frameon=False,
        loc="lower left",
        ncol=2,
        fontsize=9.3,
        columnspacing=1.1,
        handlelength=1.7,
    )
    for j, (k, color) in enumerate(
        (("full", ORANGE), ("activity", BLUE), ("direction", VIOLET))
    ):
        dots(parts, j, shares[k][:, -1], color, spread=0.14)
    parts.set(
        xticks=[0, 1, 2],
        xticklabels=["Both", "Activity", "Direction"],
        xlim=(-0.44, 2.44),
        xlabel="Component using the link at usual cost",
    )
    finish(
        fig,
        root / "night-cost.png",
        "Open points and thin lines show seven starting motors. Solid points show means. Bands give pointwise 95% intervals. Equal shares are marked at 50%.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/night-cost"))
    plot(parser.parse_args().root)
