"""Compare neural and sensory interventions across the held-out lineages."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels


def plot(root):
    blocks = load(root / "summary.json")["blocks"][1:]

    def scores(query):
        return np.array([v for r in blocks for v in r["performance"][query]])

    fig, (a, b, c) = panels(
        "What does the organism remember through its own scent?",
        (
            "Exchange at the last decision",
            "Replay an entire scent history",
            "Different ways to succeed",
        ),
        height=5.4,
        width=14.5,
        bottom=0.252,
        space=0.37,
    )
    base = scores("intact")
    neural = scores("switch_private")
    last = scores("switch_scent")
    sequence = scores("switch_sequence")
    for ax in (a, c):
        ax.axhline(0.5, color=GRAY, ls="--", lw=1)
        ax.set(ylim=(-0.03, 1.04))
    a.set(
        ylabel="Beneficial intake",
        xticks=range(3),
        xticklabels=["Intact", "Exchange\nactivity", "Exchange\nscent"],
    )
    for y in zip(base, neural, last, strict=True):
        a.plot(range(3), y, color=GRAY, alpha=0.26, lw=0.65)
    for i, (y, color) in enumerate(
        zip((base, neural, last), (TEAL, ORANGE, BLUE), strict=True)
    ):
        a.scatter(np.full(len(y), i), y, s=9, alpha=0.32, color=color)
        a.scatter(i, y.mean(), s=62, color=color, edgecolors="white", lw=1, zorder=3)
        a.text(
            i + 0.09,
            y.mean(),
            f"{y.mean():.3f}",
            color=color,
            va="center",
            fontsize=10,
            weight="bold",
        )
    a.set_xlim(-0.2, 2.58)
    b.plot([-0.1, 1], [-0.1, 1], color=GRAY, ls="--", lw=1)
    b.scatter(
        base - last,
        base - sequence,
        s=24,
        facecolor=TEAL,
        alpha=0.65,
        edgecolors="white",
        lw=0.45,
    )
    b.set(
        xlabel="Loss from final reading alone",
        ylabel="Loss from entire history",
        xlim=(-0.083, 0.94),
        ylim=(-0.083, 0.94),
    )
    for j, i in enumerate(
        (np.argmax(base - last), np.argmax(base - sequence), np.argmax(base - neural))
    ):
        label = f"{blocks[i // 16]['seed']}, population {i % 16}"
        c.plot(
            [0, 1, 2, 3],
            [base[i], last[i], sequence[i], neural[i]],
            marker=("o", "s", "^")[j],
            lw=1.9,
            color=(TEAL, ORANGE, BLUE)[j],
            label=label,
        )
    c.set(
        xticks=range(4),
        xticklabels=["Intact", "Final\nscent", "Scent\nhistory", "Private\nactivity"],
        ylabel="Beneficial intake",
    )
    c.tick_params(axis="x", labelsize=9.5)
    finish(
        fig,
        root / "exchange.png",
        "Each line at left and point in the center represents one of 48 held-out populations. Large dots show means. Right shows the strongest effect of each intervention, selected after the test.",
        legend=c,
        columns=1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/field-memory"))
    plot(p.parse_args().root)
