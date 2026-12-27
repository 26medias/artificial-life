"""Behavior of unselected controllers and survival contrasts by training seed."""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "collective"
LABELS = {"direct": "Direct strikes", "interference": "Target interference"}
COLORS = {"direct": "#08786c", "interference": "#bc5615"}
CONTROLS = {
    "transparent": "Peers transparent",
    "occluded": "Peer signals masked",
    "scrambled": "Velocity scrambled",
    "motionless": "Velocity set to zero",
    "blind_training": "Trained with transparency",
    "occluded_training": "Trained with masking",
}


def main():
    data = json.loads((ROOT / "evaluation/summary.json").read_text())
    prior = json.loads((ROOT / "prior.json").read_text())["records"]
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "text.color": "#163237",
            "axes.labelcolor": "#405860",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#acbcc0",
            "xtick.color": "#405860",
            "ytick.color": "#405860",
        }
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.subplots_adjust(left=0.067, right=0.97, bottom=0.21, top=0.76, wspace=0.55)
    fig.text(
        0.025,
        0.91,
        "Two outcomes of selection for survival",
        fontsize=17,
        weight="bold",
    )
    for ax, title in zip(
        [a, b], ["Motion without an attacker", "Change in time alive"], strict=True
    ):
        ax.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=11)
        ax.grid(color="#d9e4e2", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.labelpad = 9
    a.scatter(
        [r["nearest_distance"] for r in prior],
        [r["polarization"] for r in prior],
        s=17,
        c="#8c9ca9",
        alpha=0.52,
        linewidth=0,
        label="256 unselected networks",
    )
    for i, (name, color) in enumerate(COLORS.items()):
        arms = [
            record["arms"] for record in data["records"] if record["pressure"] == name
        ]
        a.scatter(
            [x["intact"]["absent"]["nearest_distance"] for x in arms],
            [x["intact"]["absent"]["polarization"] for x in arms],
            s=75,
            c=color,
            marker=["o", "D"][i],
            edgecolor="white",
            lw=0.8,
            label=LABELS[name],
            zorder=4,
        )
        for j, control in enumerate(CONTROLS):
            contrasts = (
                np.array(
                    [
                        x["intact"]["lethal"]["survival"]
                        - x[control]["lethal"]["survival"]
                        for x in arms
                    ]
                )
                * data["test"]["steps"]
            )
            y = j + (i - 0.5) * 0.31
            b.hlines(y, contrasts.min(), contrasts.max(), lw=1.3, color=color, zorder=2)
            b.scatter(
                contrasts,
                np.full_like(contrasts, y),
                s=16,
                facecolor="white",
                edgecolor=color,
                linewidth=0.9,
                zorder=3,
            )
            b.scatter(
                contrasts.mean(), y, s=38, marker=["o", "D"][i], c=color, zorder=4
            )
    a.set(
        xlim=(0, 0.92),
        ylim=(-0.035, 1.04),
        xlabel="Mean nearest distance",
        ylabel="Polarization",
    )
    b.axvline(0, ls="--", lw=1.0, color="#2e4749")
    b.set(
        ylim=(len(CONTROLS) - 0.5, -0.5),
        yticks=np.arange(len(CONTROLS)),
        yticklabels=list(CONTROLS.values()),
        xlim=(-10, 23.5),
        xticks=[-8, 0, 8, 16],
        xlabel="Ticks per individual, intact minus control",
    )
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.99, 0.977),
        ncols=3,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.025,
        0.035,
        "Each selected point on the left is a separate fit. On the right, open points show the five fits and filled markers their means. Each fit uses 256 paired test worlds.",
        color="#405860",
        fontsize=9.4,
    )
    fig.savefig(ROOT / "alignment.png", dpi=160)
    plt.close(fig)
    frequency_plot()


def frequency_plot():
    records = json.loads((ROOT / "frequency.json").read_text())["records"]
    p = np.linspace(0, 1, 151)
    weights = np.stack(
        [math.comb(13, k) * p**k * (1 - p) ** (13 - k) for k in range(14)]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.087, right=0.965, top=0.75, bottom=0.235, wspace=0.24)
    fig.text(0.026, 0.90, "Survival in randomly formed groups", weight="bold", size=16)
    for ax, pressure in zip(axes, LABELS, strict=True):
        ax.set_title(LABELS[pressure], loc="left", pad=11, size=12, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(lw=0.65, color="#dae3e6")
        ax.axhline(0, color="#35464a", ls="--", lw=1.1)
        ax.tick_params(length=0, pad=6)
        ax.set(xlim=(0, 1), xticks=np.arange(0, 1.1, 0.25))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("Frequency of peer vision in population", labelpad=9)
        for mode, color, label in [
            ("transparent", "#185a91", "Transparent peers"),
            ("occluded", "#b34c14", "Masked peer signals"),
        ]:
            rows = [
                r for r in records if r["pressure"] == pressure and r["filter"] == mode
            ]
            effects = (
                np.array([np.subtract(r["visible"], r["blind"]) for r in rows])
                @ weights
            )
            ax.fill_between(p, effects.min(0), effects.max(0), color=color, alpha=0.13)
            ax.plot(p, effects.mean(0), color=color, lw=2.3, label=label)
    axes[0].set_ylabel("Living time, intact minus control", labelpad=9)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        ncols=2,
        frameon=False,
        bbox_to_anchor=(0.98, 0.97),
    )
    fig.text(
        0.026,
        0.037,
        "Curves weight measured survival by the binomial distribution of 13 neighbors. Shading spans the five fits. Vertical scales differ.",
        color="#405860",
        fontsize=9.5,
    )
    fig.savefig(ROOT / "frequency.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
