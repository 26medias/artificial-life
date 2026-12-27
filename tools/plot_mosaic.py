"""Render the controlled receptor-placement and resource sweeps."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "mosaic"
PALETTE = ["#0b8076", "#5b48ae", "#b9520e", "#1c6699"]
LABELS = {
    "rooted": "Rooted",
    "stride": "Mobile",
    "inertia": "Inertial",
    "spatial": "Mobile 3D",
}


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text())["measurements"]


def main():
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "text.color": "#182d40",
            "axes.labelcolor": "#425869",
            "axes.spines.left": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c6d3d6",
            "xtick.color": "#425869",
            "ytick.color": "#425869",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.7))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.225, top=0.755, wspace=0.24)
    fig.text(0.025, 0.92, "A fixed brain in different bodies", weight="bold", size=16)
    for ax, title in zip(
        (a, b),
        ("Where should an inertial body sense?", "Which populations persist?"),
        strict=True,
    ):
        ax.set_title(
            title, loc="left", color="#182d40", weight="bold", fontsize=12, pad=12
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4e7", lw=0.7)
        ax.tick_params(length=0, pad=5)
        ax.xaxis.labelpad = 8
    placement = load("placement")
    x = [r["value"] for r in placement]
    a.axvline(0.55, linestyle="--", lw=1, color="#526979")
    for method, label, color in [
        ("hybrid", "Intact", PALETTE[2]),
        ("reset", "Memory reset", "#6b7680"),
    ]:
        ys = np.array(
            [
                [z["net"] for z in r["results"]["bodies"]["inertia"][method]["fits"]]
                for r in placement
            ]
        )
        a.fill_between(x, ys.min(1), ys.max(1), color=color, alpha=0.14, lw=0)
        a.plot(x, ys.mean(1), color=color, label=label, lw=2.1, marker="o", ms=4.2)
    a.set(
        xlabel="Receptor drift fraction",
        ylabel="Net benefit per decision",
        xlim=(-0.018, 1.02),
        ylim=(-0.03, 0.35),
        xticks=[0, 0.15, 0.3, 0.55, 0.75, 0.9, 1],
        yticks=[0, 0.1, 0.2, 0.3],
    )
    a.annotate(
        "Motor coefficient",
        xy=(0.55, 0.302),
        xytext=(0.68, 0.305),
        fontsize=9.5,
        arrowprops={"arrowstyle": "-", "color": "#6e8292", "lw": 1, "shrinkB": 6},
    )
    a.legend(loc="upper left", frameon=False, fontsize=9.5)
    regen = load("replenishment")
    x = np.arange(len(regen))
    for (kind, label), color, marker in zip(
        LABELS.items(), PALETTE, ["o", "s", "D", "^"], strict=True
    ):
        y = [
            m["results"]["bodies"][kind]["hybrid"]["mean"]["surviving_worlds"]
            / m["results"]["worlds"]
            for m in regen
        ]
        b.plot(
            x,
            y,
            label=label,
            color=color,
            lw=1.9,
            marker=marker,
            ms=5,
            mfc="white",
            mew=1.2,
        )
    b.set(
        xlabel="Missing stock replenished per tick",
        ylabel="Worlds still occupied at tick 400",
        ylim=(-0.04, 1.05),
        xticks=x,
        xticklabels=[f"{100 * m['value']:g}%" for m in regen],
        yticks=[0, 0.25, 0.5, 0.75, 1],
        yticklabels=["0%", "25%", "50%", "75%", "100%"],
    )
    b.legend(
        ncol=4,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(-0.115, 1.343),
        fontsize=9.5,
    )
    fig.text(
        0.025,
        0.035,
        "Left, a fixed cohort with shading across five training seeds.   Right, 128 worlds per seed, finite energy and reproduction. Points mark tested settings.",
        fontsize=9.2,
        color="#425869",
    )
    fig.savefig(ROOT / "transfer.png", dpi=160)


if __name__ == "__main__":
    main()
