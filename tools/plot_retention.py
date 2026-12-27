"""Retention, reversal and free-choice performance of the frozen hybrid policies."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STORES = {
    "recent5": ("Trained queue · 5", "#677787", "o"),
    "sharp80": ("Narrow queue · 80", "#177bb3", "s"),
    "merge5": ("Update · 5", "#d67919", "v"),
    "merge80": ("Update · 80", "#007966", "D"),
    "slow16": ("Slow update · 16", "#93468e", "^"),
}
INK = "#163237"
GRAY = "#405860"


def render(data, path):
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
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.2))
    fig.subplots_adjust(left=0.068, right=0.982, bottom=0.22, top=0.69, wspace=0.29)
    fig.text(
        0.028,
        0.902,
        "What changes when a private memory persists?",
        fontsize=17,
        weight="bold",
    )
    for ax, label, case, sub in zip(
        axes,
        ["Three recurring distractors", "All distractors unique", "One cue reverses"],
        ["other3", "other64", "reverse"],
        ["Other contacts", "Other contacts", "Contacts after reversal"],
        strict=True,
    ):
        reverse = case == "reverse"
        steps = [0, 1, 2, 4, 8] if reverse else [0, 4, 16, 64]
        x = np.arange(len(steps))
        ax.set_title(label, loc="left", weight="bold", pad=9, fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(color="#dce5e4", lw=0.65)
        ax.axhline(0, color="#657482", ls="--", lw=0.85)
        ax.set_xticks(x, labels=steps)
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel(sub, labelpad=9)
        if reverse:
            ax.set(ylim=(-1.1, 1.1), yticks=np.arange(-1, 1.1, 0.5))
        else:
            ax.set(ylim=(-0.08, 1.06), yticks=np.arange(0, 1.1, 0.25))
        for i, (key, (label, color, marker)) in enumerate(STORES.items()):
            vals = [
                data["summary"][key][f"noisy/{case}/choice/{k}"]["mean"] for k in steps
            ]
            means = np.array([v["mean"] for v in vals])
            bounds = np.array([[v["min"], v["max"]] for v in vals])
            shift = (i - 2) * 0.027
            ax.vlines(x + shift, bounds[:, 0], bounds[:, 1], color=color, lw=1.4)
            ax.plot(
                x + shift,
                means,
                label=label,
                color=color,
                lw=1.8,
                marker=marker,
                ms=6,
                markeredgewidth=0.8,
                markeredgecolor="white",
            )
    axes[0].set_ylabel("Change in choice probability", labelpad=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.019, 0.869),
        ncols=5,
        columnspacing=2,
        frameon=False,
    )
    fig.text(
        0.028,
        0.039,
        "Original benefit minus original injury, with sensory noise. Negative values favor the new effect after reversal. Bars span five fits. Horizontal spacing is categorical.",
        color=GRAY,
        fontsize=9.4,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", type=Path, nargs="?", default=Path("results/retention/summary.json")
    )
    p.add_argument("--out", type=Path, default=Path("results/retention/retention.png"))
    a = p.parse_args()
    render(json.loads(a.data.read_text()), a.out)
