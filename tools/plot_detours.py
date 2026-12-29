"""Plot each follow-up steering network, without pooling the development pair."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments import detours as d
from alife.experiments.archive import load
from tools import figures as f
from tools.detour_report import summarize


def plot(root=d.ROOT):
    result, rows, side = summarize(load(root / "trials.json.gz"))
    follow = sorted(
        (r for r in side if not r["development"]),
        key=lambda r: r["predicted"] == "lower",
    )
    records = {(r["seed"], r["field"]): r for r in rows if r["training"] == "mixed"}
    fig, (left, right) = f.panels(
        "One good detour can hide a preference for one side",
        ("Which route was short enough?", "What did the beetles need to sense?"),
        width=14.5,
        height=5.9,
        left=0.123,
        bottom=0.22,
        space=0.50,
    )
    first = result["upper"]
    xs = np.arange(len(follow))
    names = ("Both", "Top only", "Bottom only", "Neither")
    for j, k in enumerate(("pocket", "upper", "lower", "neither")):
        for i, r in enumerate(follow):
            row = records[(r["seed"], k)]
            rate = row["meals"] / row["cases"]
            if rate not in (0, 1):
                raise ValueError("Use a continuous legend for partial success")
            left.scatter(
                i,
                j,
                s=114,
                marker="s",
                facecolor=f.TEAL if rate else "#e9eeee",
                edgecolor="white",
                lw=0.9,
            )
            if not rate:
                left.scatter(i, j, s=18, marker="x", lw=1, color=f.GRAY)
    left.grid(False)
    left.set_xlim(-0.7, len(xs) - 0.3)
    left.set_ylim(3.48, -1.21)
    left.set_xticks([])
    left.set_yticks(range(len(names)), names)
    left.tick_params(labelsize=11)
    left.axvline(first - 0.5, color=f.MUTED, lw=1.25)
    for x, label in (
        ((first - 1) * 0.5, f"{first} favored the top"),
        ((first + len(xs) - 1) * 0.5, f"{len(xs) - first} bottom"),
    ):
        left.text(x, -0.79, label, weight="bold", ha="center", va="center")
    left.set_xlabel(
        "Each column is one brain, grouped by its earlier choice.",
        fontsize=10.6,
        labelpad=15,
    )
    probes = [
        ("deep", "All senses"),
        ("swap_whiskers", "Swap contact tips"),
        ("no_recurrence", "Erase private state"),
        ("no_whiskers", "Hide feeler contact"),
        ("no_bump", "Hide blocked steps"),
        ("no_smell", "Hide all scent"),
        ("no_touch", "Hide all contact"),
        ("swap_smell", "Swap scent tips"),
    ]
    for j, (key, _label) in enumerate(probes):
        values = [records[(r["seed"], key)] for r in follow]
        y = np.linspace(-0.155, 0.155, len(follow)) + j
        x = np.array([100 * r["meals"] / r["cases"] for r in values])
        col = f.TEAL if key == "deep" else f.BLUE
        right.scatter(
            x, y, s=17, alpha=0.71, facecolor="white", edgecolor=col, lw=0.8, zorder=3
        )
        right.scatter(x.mean(), j, s=65, marker="D", color=f.ORANGE, zorder=4)
        right.text(
            1.014,
            j,
            f"{x.mean():.1f}%",
            transform=right.get_yaxis_transform(),
            va="center",
            ha="left",
            weight="bold",
            fontsize=10.4,
        )
    right.set_xlabel("Meals reached on deeper ground (%)")
    right.set_yticks(range(len(probes)), [p[1] for p in probes])
    right.set_xticks(np.arange(0, 101, 20))
    right.set_xlim(-2.5, 102.5)
    right.set_ylim(len(probes) - 0.5, -0.5)
    fig.subplots_adjust(right=0.94)
    f.finish(
        fig,
        root / "detours.png",
        "Left   A green square means 512 meals in 512 trips. A cross means none.       Right   Each circle is one brain on 512 trips. The diamond is the mean of all 24.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=d.ROOT)
    plot(parser.parse_args().root)
