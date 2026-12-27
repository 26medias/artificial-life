"""Contrast forecast interventions with synchronized and asynchronous replays."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "modulation" / "extended"
LABELS = {
    "direct": "Immediate",
    "leaky": "Fixed kinetics",
    "fitted": "Learned kinetics",
}
COLORS = {"direct": "#08796d", "leaky": "#bd5812", "fitted": "#4556a5"}


def render():
    rows = json.loads((ROOT / "summary.json").read_text())["records"]
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "text.color": "#17363a",
            "axes.labelcolor": "#405860",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#acbcc0",
            "xtick.color": "#405860",
            "ytick.color": "#405860",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 4.95))
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.22, top=0.75, wspace=0.305)
    fig.text(0.023, 0.897, "What determines when to forget?", weight="bold", size=17)
    for ax, label in zip(
        [a, b],
        ["Change the forecast before an injury", "Replace the personal signal"],
        strict=True,
    ):
        ax.set_title(label, loc="left", size=12, weight="bold", pad=10)
        ax.set_axisbelow(True)
        ax.grid(color="#dbe3e4", lw=0.7)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.labelpad = 9
        ax.yaxis.labelpad = 9
    for i, (kind, label) in enumerate(LABELS.items()):
        x = np.arange(11) / 10
        z = np.array([r["violations"][kind]["benefit"]["clamp_injury"] for r in rows])
        color = COLORS[kind]
        a.fill_between(x, z.min(0), z.max(0), color=color, alpha=0.08)
        a.plot(
            x,
            z.mean(0),
            color=color,
            lw=1.9,
            marker=["o", "s", "D"][i],
            ms=4.5,
            label=label,
        )
        for j, case in enumerate(("reverse", "asynchronous")):
            values = [
                r["cases"][case]["scores"][kind + "-" + kind + "_yoked"] for r in rows
            ]
            loc = j + (i - 1) * 0.17
            b.vlines(loc, min(values), max(values), color=color, lw=1.6)
            b.scatter(
                [loc] * len(values),
                values,
                facecolor="white",
                edgecolor=color,
                s=19,
                zorder=3,
            )
            b.scatter(
                loc,
                np.mean(values),
                s=54,
                marker=["o", "s", "D"][i],
                color=color,
                zorder=4,
            )
    a.set(
        xlabel="Imposed probability of benefit",
        ylabel="Multiplier on older entries",
        ylim=(-0.04, 1.06),
        xlim=(-0.025, 1.025),
    )
    b.axhline(0, color="#425953", ls="--", lw=1.0)
    b.set(
        xticks=[0, 1],
        xticklabels=["Same tick", "Different ticks"],
        ylabel="Loss of net benefit per decision",
        xlabel="Timing of reversal across lives",
        xlim=(-0.52, 1.52),
        ylim=(-0.008, 0.118),
    )
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.985, 0.96),
        frameon=False,
        ncols=3,
        columnspacing=1.7,
    )
    fig.text(
        0.023,
        0.038,
        "Left uses identical histories with seven benefits. Right fixes life length and reversal probability. Ranges show five fits and solid markers show means.",
        fontsize=9.4,
        color="#405860",
    )
    fig.savefig(ROOT / "timing.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    render()
