"""Draw the comparison from the recorded seed curves and paired probes."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"hybrid": "#03786e", "latent": "#c85c05", "recurrent": "#5047ac"}
INK = "#14283a"
MUTED = "#435c6a"


def figure(results):
    mpl.rcParams.update(
        {
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#b3c1c8",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 4.7), gridspec_kw={"width_ratios": [1.8, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.974, wspace=0.23, top=0.74, bottom=0.22)
    steps = results["cases"]["reversal"]["steps"]
    on = steps // 2 + 0.5
    axes[0].axvspan(on, steps + 0.5, color="#f1f5f7", zorder=-3)
    axes[0].axvline(on, color="#6e8292", linewidth=1, ls="--", zorder=-1)
    axes[0].text(on + 4.2, -0.69, "Effects reverse", fontsize=10, color=MUTED)
    for i, (method, color) in enumerate(COLORS.items()):
        runs = [record for record in results["records"] if record["method"] == method]
        curves = np.array([run["cases"]["reversal"]["curve"] for run in runs])
        steps_x = np.arange(steps) + 1
        grouped = [x["probe"] for x in runs]
        gaps = list(grouped[0])
        contrast = np.array([[item[g]["difference"] for g in gaps] for item in grouped])
        for ax, x, y in zip(
            axes, [steps_x, np.arange(len(gaps))], [curves, contrast], strict=True
        ):
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.12, lw=0)
            line = ax.plot(
                x,
                y.mean(0),
                color=color,
                label=method.title(),
                lw=2.7 if i == 0 else 1.9,
                ls="--" if method == "latent" else "-",
                marker=["o", "s", "D"][i] if ax == axes[1] else None,
                markersize=[8, 4.5, 5][i],
                clip_on=False,
            )[0]
            if i == 1:
                line.set_dashes([2, 2.6])
    axes[0].set(
        xlabel="Decision in life",
        ylabel="Net benefit per decision",
        xlim=(0.5, steps + 0.5),
        ylim=(-0.9, 1),
        xticks=[1, 8, 16, 24, 32, 40, 48],
        yticks=[-0.8, -0.4, 0, 0.4, 0.8],
    )
    axes[1].set(
        xlabel="Intervening contacts",
        ylabel="Choice probability difference",
        xticks=np.arange(len(gaps)),
        xticklabels=gaps,
        ylim=(-0.11, 1.06),
        yticks=[0, 0.25, 0.50, 0.75, 1],
    )
    for ax, title in zip(
        axes,
        ["Response to changed consequences", "Effect of one experience"],
        strict=True,
    ):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ea", linewidth=0.8)
        ax.axhline(0, color="#9dabb5", linewidth=1, zorder=-1)
        ax.set_title(title, loc="left", pad=12, weight="bold", color=INK, fontsize=12)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.xaxis.labelpad = 8
    fig.text(0.034, 0.923, "Learning within one life", fontsize=17, weight="bold")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        frameon=False,
        ncols=3,
        bbox_to_anchor=(0.97, 0.987),
    )
    n = len(runs)
    fig.text(
        0.034,
        0.029,
        f"Lines show the mean across {n} training seeds. Shading spans their range. "
        f"Each evaluation uses {results['worlds']:,} worlds. The probe contrasts benefit with injury.",
        color=MUTED,
        fontsize=9.2,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path, default=Path("results/adaptation/learning.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/adaptation/learning.png")
    )
    args = parser.parse_args()
    figure(json.loads(args.input.read_text())).savefig(args.out, dpi=160)
