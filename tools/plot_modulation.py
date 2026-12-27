"""Show the timing of signal changes, behavior and paired feedback probes."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "modulation"
COLORS = {"direct": "#006e64", "leaky": "#b14a13", "best": "#395e92", "full": "#798695"}
LABELS = {
    "direct": "Immediate",
    "leaky": "Leaky",
    "best": "Fixed at 0.90",
    "full": "Full strength",
}
INK = "#18363a"
GRAY = "#3b5459"


def render():
    data = json.loads((ROOT / "summary.json").read_text())
    rows = data["records"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#acbcc0",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.1))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.23, top=0.69, wspace=0.35)
    fig.text(
        0.022,
        0.908,
        "A change of consequences in the middle of a life",
        size=17,
        weight="bold",
    )
    for ax, label in zip(
        axes,
        (
            "Strength applied to older records",
            "Net benefit per decision",
            "What if the last outcome changed?",
        ),
        strict=True,
    ):
        ax.set_title(label, loc="left", size=11.5, weight="bold", pad=10)
        ax.set_axisbelow(True)
        ax.grid(color="#dbe3e4", lw=0.7)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.labelpad = 10
    for ax in axes[:2]:
        ax.axvline(0, color="#677877", ls="--", lw=1.1)
        ax.set_xlabel("Decisions from reversal")
    axes[0].set(xlim=(-4, 14), ylim=(0, 1.08), xticks=[-4, 0, 4, 8, 12])
    axes[1].set(xlim=(-8, 44), ylim=(-0.92, 0.94), xticks=[-8, 0, 8, 16, 24, 32, 40])
    axes[1].axhline(0, color="#74878d", lw=0.85)
    x = np.arange(96) - 48
    for off, (k, col) in enumerate(COLORS.items()):
        a = [r["cases"]["reverse"] for r in rows]
        y = np.array([v["net"][k] for v in a])
        axes[1].plot(
            x, y.mean(0), color=col, lw=2, zorder=4 - off * 0.2, label=LABELS[k]
        )
        if k not in ("direct", "leaky"):
            continue
        rates = np.array([v["regulation"][k]["multiplier"] for v in a])
        axes[0].fill_between(x, rates.min(0), rates.max(0), color=col, alpha=0.15)
        axes[0].plot(x, rates.mean(0), color=col, marker="o", ms=3.8, lw=1.9)
        for i, (initial, change) in enumerate(
            [
                ("benefit", "repeat"),
                ("benefit", "reverse"),
                ("injury", "repeat"),
                ("injury", "reverse"),
            ]
        ):
            pts = [r["violations"][k][initial][change] for r in rows]
            row = i + (off - 0.5) * 0.29
            axes[2].hlines(row, min(pts), max(pts), lw=1.6, color=col)
            axes[2].scatter(
                pts, [row] * len(pts), s=15, color="white", edgecolors=col, zorder=3
            )
            axes[2].scatter(
                np.mean(pts), row, s=38, marker=["o", "D"][off], color=col, zorder=4
            )
    axes[2].set(
        yticks=[0, 1, 2, 3],
        yticklabels=["Gain → gain", "Gain → harm", "Harm → harm", "Harm → gain"],
        ylim=(3.6, -0.6),
        xlim=(-0.045, 1.045),
        xlabel="Multiplier after feedback",
    )
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.015, 0.86),
        frameon=False,
        ncols=4,
        columnspacing=2.5,
    )
    fig.text(
        0.022,
        0.038,
        "Left and center use 16 materials, with feedback arriving one decision after contact. Right shows a paired intervention after seven similar outcomes. Ranges span five fits.",
        fontsize=9.5,
        color=GRAY,
    )
    fig.savefig(ROOT / "modulation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    render()
