"""Draw the three timescales shown in the project overview from study summaries."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from alife.experiments.archive import load
from tools.figures import GRAY, INK, MUTED, ORANGE, PALE, TEAL


def plot(root):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.4, 4.85))
    fig.subplots_adjust(left=0.049, right=0.973, top=0.65, bottom=0.225, wspace=0.27)
    for ax, time, question, measure in (
        (
            a,
            "01    ONE ENCOUNTER",
            "Which memory changes escape?",
            "Escape on the next approach",
        ),
        (
            b,
            "02    ONE LIFETIME",
            "Can a body relearn its motor?",
            "Net energy per tick × 1,000",
        ),
        (
            c,
            "03    GENERATIONS",
            "Does memory pay for itself?",
            "Inherited memory slots per living body",
        ),
    ):
        ax.text(
            0,
            1.58,
            time,
            fontsize=10.5,
            weight="bold",
            color=TEAL,
            transform=ax.transAxes,
        )
        ax.text(
            0,
            1.38,
            question,
            fontsize=13.3,
            weight="bold",
            color=INK,
            transform=ax.transAxes,
        )
        ax.text(0, 1.14, measure, fontsize=11.4, color=MUTED, transform=ax.transAxes)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=PALE, lw=0.85)
        ax.tick_params(length=0, pad=6, labelsize=10.8, colors=MUTED)
        ax.spines[:].set_visible(False)
        ax.xaxis.label.set_color(MUTED)
        ax.xaxis.labelpad = 10

    swap = load(root / "recall/summary.json")
    escapes = swap["estimates"]["history.8.familiar.combinations"]["mean"]
    for i, code in enumerate(("++++", "+---", "-+++", "----")):
        y = escapes[swap["levels"].index(code)] * 100
        color = TEAL if code.startswith("-") else ORANGE
        a.bar(i, y, width=0.58, color=color, alpha=0.93)
        if y == 0:
            a.plot(
                [i - 0.29, i + 0.29], [0, 0], lw=3, color=color, solid_capstyle="butt"
            )
        a.text(
            i,
            y + 4,
            f"{y:.1f}%" if y else "0%",
            ha="center",
            color=INK,
            fontsize=11,
            weight="bold",
        )
    a.set(ylim=(-1.5, 105), yticks=(0, 50, 100), yticklabels=("0%", "50%", "100%"))
    a.set_xticks(range(4), ("None", "All except\nrecord", "Record\nonly", "All"))
    a.set_xlabel("Parts given the injury history", fontsize=11.6)

    motor = load(root / "motor/summary.json")
    step = motor["design"]["window"]
    ticks = np.arange(8) * step + step / 2
    b.axhline(0, color=GRAY, lw=0.9)
    b.axvline(4 * step, color=GRAY, ls="--", lw=1.25)
    for key, color, marker, title, y in (
        ("retained", ORANGE, "D", "Full retention", -16.8),
        ("fading", TEAL, "o", "1% decay", 6.1),
    ):
        trial = motor["means"][key]["windows"]
        curve = [w["net"] * 1000 for w in trial["initial"] + trial["reversed"]]
        b.plot(ticks, curve, c=color, marker=marker, lw=2.5, ms=5.5)
        b.text(617, y, title, ha="right", color=color, weight="bold", fontsize=10.5)
    b.text(340, 24, "Motor flips", color=MUTED, fontsize=10.8)
    b.set(
        xticks=(0, 160, 320, 480, 640),
        xlim=(0, 640),
        ylim=(-30, 31),
        yticks=(-25, 0, 25),
    )
    b.set_xlabel("Tick", fontsize=11.6)

    populations = load(root / "capacity/summary.json")["populations"]
    for effect, title, color, marker, y in (
        ("stable", "Stable outcomes", TEAL, "o", 4.99),
        ("random", "Random outcomes", ORANGE, "D", 2.06),
    ):
        rows = [
            r["history"]
            for r in populations
            if r["law"] == effect and r["mode"] == "inherited"
        ]
        clock = [s["tick"] for s in rows[0]]
        paths = np.array([[s["capacity"] for s in row] for row in rows])
        c.plot(clock, paths.T, lw=1.0, color=color, alpha=0.28)
        c.plot(
            clock,
            paths.mean(0),
            lw=2.65,
            color=color,
            marker=marker,
            markevery=3,
            ms=5.1,
        )
        c.text(20, y, title, color=color, weight="bold", fontsize=10.5)
    c.set(
        xlim=(-35, 2135),
        xticks=(0, 700, 1400, 2100),
        ylim=(1.70, 5.43),
        yticks=(2, 3, 4, 5),
    )
    c.set_xlabel("Tick", fontsize=11.6)
    fig.savefig(root / "overview.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    plot(parser.parse_args().root)
