"""Shared plot conventions for paired artificial-life experiments."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

INK = "#17363a"
MUTED = "#405860"
TEAL = "#08796d"
ORANGE = "#bd5812"
BLUE = "#4556a5"
VIOLET = "#8b447b"
PALE = "#dbe3e4"
GRAY = "#617378"


def panels(
    title,
    labels,
    *,
    width=13.7,
    height=5.05,
    left=0.07,
    right=0.98,
    bottom=0.24,
    space=0.34,
):
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#acbcc0",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, axes = plt.subplots(1, len(labels), figsize=(width, height))
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=0.745, wspace=space)
    fig.text(0.021, 0.887, title, weight="bold", fontsize=17)
    for ax, label in zip(axes, labels, strict=True):
        ax.set_title(label, loc="left", size=12, weight="bold", pad=11)
        ax.set_axisbelow(True)
        ax.grid(color=PALE, lw=0.7)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.labelpad = 9
        ax.yaxis.labelpad = 9
    return fig, axes


def dots(ax, x, values, color, marker="o", *, label=None, spread=0.04):
    """Every run is visible. A filled symbol gives the unweighted mean."""
    values = np.asarray(values)
    ax.vlines(x, values.min(), values.max(), color=color, lw=1.3, alpha=0.75)
    shift = np.linspace(-spread, spread, len(values)) if len(values) > 1 else 0.0
    ax.scatter(
        x + shift, values, facecolors="white", edgecolors=color, lw=1.15, s=20, zorder=3
    )
    ax.scatter(
        x, values.mean(), marker=marker, s=50, color=color, zorder=4, label=label
    )


def paired_row(
    ax,
    data,
    key,
    row,
    color,
    *,
    index=-1,
    scale=1,
    spread=0.24,
    marker="o",
    label=None,
):
    """Draw an archived estimate, its interval and the independent observations.

    Use the exact membership of paired_blocks. Keep missing estimates visible.
    """
    n = len(data["development"])
    values = data["fits"][key][n:]
    offsets = np.linspace(-spread, spread, len(values)) if len(values) > 1 else [0]
    for value, offset in zip(values, offsets, strict=True):
        if value is not None:
            ax.scatter(
                value[index] * scale,
                row + offset,
                s=19,
                facecolors="white",
                edgecolors=color,
                lw=1,
                zorder=3,
            )
    if key not in data["estimates"]:
        ax.text(
            0.98,
            row,
            "undefined",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=GRAY,
        )
        return
    estimate = data["estimates"][key]
    low, high = estimate["percentiles"][index]
    ax.hlines(row, low * scale, high * scale, color=color, lw=2.7, zorder=4)
    ax.scatter(
        estimate["mean"][index] * scale,
        row,
        s=47,
        color=color,
        marker=marker,
        zorder=5,
        label=label,
    )


def finish(fig, path, caption, *, legend=None, columns=2):
    if legend is not None:
        handles, labels = legend.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncol=columns,
            frameon=False,
            loc="upper right",
            bbox_to_anchor=(0.989, 0.966),
            fontsize=10.5,
            handletextpad=0.5,
            columnspacing=1.3,
        )
    fig.text(0.022, 0.03, caption, color=MUTED, fontsize=9.3)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
