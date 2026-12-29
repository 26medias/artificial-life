"""Show what breaks when a policy loses access to repeated sources."""

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from alife.analysis import tiles as t
from alife.analysis.measurements import decode
from alife.experiments.archive import load
from alife.habitats.wayfinding import SCALE, SPACES
from tools.figures import (
    BLUE,
    GRAY,
    INK,
    MUTED,
    ORANGE,
    PALE,
    TEAL,
    VIOLET,
    finish,
    paired_row,
    panels,
)

TRACES = (
    (227102, "Long traverse"),
    (227110, "Nearby copies"),
    (227112, "Repeated local returns"),
)


def plot(root):
    data = load(root / "summary.json")
    fig, (supply, changes, loss) = panels(
        "Where does the next meal come from?",
        (
            "Lower store on the plane",
            "Different copy from last meal",
            "Loss when only the nearest remain",
        ),
        width=18.5,
        height=6.35,
        left=0.057,
        bottom=0.22,
        space=0.44,
    )
    n = len(data["seeds"])
    fits = np.arange(1, n + 1)
    for ax in (supply, changes):
        ax.axvspan(0.5, 0.5 + len(data["development"]), color=PALE, alpha=0.75)
        ax.set(
            xticks=fits, xlim=(0.5, n + 0.5), xlabel="Fit in seed order · first shaded"
        )
    for j, (key, label, color, marker) in enumerate(
        (
            ("repeated", "All copies", TEAL, "o"),
            ("nearest", "Nearest", ORANGE, "s"),
            ("last", "Last used", VIOLET, "D"),
        )
    ):
        y = np.array(data["fits"][f"plane.intact.{key}.late"])[:, 0]
        supply.scatter(
            fits + 0.21 * (j - 1),
            y * 100,
            color=color,
            s=25,
            marker=marker,
            zorder=3,
            label=label,
        )
    supply.set(ylim=(-2.5, 67), ylabel="Capacity remaining (%)")
    for delta, body, color, marker in (
        (-0.12, "plane", TEAL, "o"),
        (0.12, "volume", BLUE, "^"),
    ):
        values = data["fits"][f"{body}.intact.repeated.new_copy"]
        y = np.array([v[0] if v is not None else np.nan for v in values])
        changes.scatter(
            fits + delta,
            y * 100,
            color=color,
            marker=marker,
            label=body.title(),
            s=30,
            zorder=3,
        )
        for i, arm in enumerate(t.ARMS):
            paired_row(
                loss,
                data,
                f"{body}.{arm}.repeated-nearest.late",
                3 - i - delta * 1.65,
                color,
                marker=marker,
                scale=100,
                spread=0.13,
            )
    changes.set(ylim=(-5, 105), ylabel="Same-nutrient returns (%)")
    changes.legend(frameon=False, loc="center left")
    loss.axvline(0, color=GRAY, lw=1)
    loss.set_yticks([3, 2, 1, 0], ["Intact", "Erased", "Reversed", "Uniform"])
    loss.set(ylim=(-0.54, 3.54), xlabel="Lower store (percentage points)")
    finish(
        fig,
        root / "tiles.png",
        "After move 384. Left and right use moves 417–480. Center counts receipts with a previous meal of that kind. At right, circles show eleven follow-ups and filled points show means with paired 95% intervals.",
        legend=supply,
        columns=3,
    )


def paths(root, seed, *, subject=0, steps=32):
    """Reconstruct the location at the fork and both futures without wrapping."""
    terrain = SPACES["plane"]
    data = load(root / f"{seed}.json.gz")["records"]["plane"]
    cfg = t.DESIGN
    if not 0 <= subject < cfg.worlds or not 1 <= steps <= cfg.end - cfg.before:
        raise ValueError("Choose an archived individual and a post-fork interval")
    layout = t.w.board(data["layout"], terrain, cfg)
    bound, start, centers, vectors, gust = layout
    row = data["records"]["intact"]
    prefix = decode(row["prefix"], torch.Size((cfg.worlds, cfg.before)))[subject]
    vec = vectors[subject]
    origin = start[subject] + (vec[prefix] + gust[: cfg.before, subject]).sum(0)
    retained = torch.tensor(row["nearest"]["keep"])[subject]
    traces = []
    for key in ("repeated", "nearest"):
        motor, meals, *_ = t.recover(row, key, layout, terrain, cfg)
        motion = (
            vec[motor[:steps, subject]] + gust[cfg.before : cfg.before + steps, subject]
        )
        points = torch.cat((torch.zeros_like(motion[:1]), motion.cumsum(0)))
        traces.append((points.numpy() / SCALE, meals[:steps, subject].sum(0).tolist()))
    sources = centers[subject] + retained * bound - origin
    return traces, sources.numpy() / SCALE, bound.numpy() / SCALE


def examples(root):
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 9.1))
    fig.subplots_adjust(
        left=0.092, bottom=0.117, top=0.817, right=0.977, wspace=0.25, hspace=0.28
    )
    fig.text(
        0.027,
        0.924,
        "One path splits when supplies change",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.027,
        0.878,
        "First individual in each example. Both rows start from the same history. Motion noise stays matched over the next 32 decisions.",
        color=MUTED,
        fontsize=11,
    )
    for i, (seed, title) in enumerate(TRACES):
        traces, sources, bounds = paths(root, seed)
        extent = np.vstack([p for p, _ in traces] + [sources])
        lower, upper = extent.min(0), extent.max(0)
        center = (lower + upper) / 2
        height = max(6, (upper[1] - lower[1]) + 2, (upper[0] - lower[0] + 2) / 1.18)
        half = np.array([1.18, 1]) * height / 2
        lo, hi = center - half, center + half
        axes[0, i].set_title(
            f"{title}  ·  {seed}", loc="left", weight="bold", fontsize=11.5, pad=10
        )
        for j, (p, counts) in enumerate(traces):
            ax = axes[j, i]
            ax.set_facecolor("#f3f6f4")
            ax.set(aspect="equal", xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            for point, color in zip(sources, (TEAL, ORANGE), strict=True):
                ranges = [
                    range(int(np.floor(a)), int(np.ceil(b)) + 1)
                    for a, b in zip(
                        (lo - point) / bounds, (hi - point) / bounds, strict=True
                    )
                ]
                for offset in product(*ranges):
                    pos = point + np.array(offset) * bounds
                    if (pos < lo - 0.5).any() or (pos > hi + 0.5).any():
                        continue
                    active = j == 0 or offset == (0, 0)
                    circle = Circle(
                        pos,
                        SPACES["plane"].radius,
                        facecolor=color + "48" if active else "none",
                        edgecolor=color if active else "#bfcdcb",
                        lw=1.25,
                        ls="-" if active else "--",
                    )
                    ax.add_patch(circle)
            ax.plot(*p.T, color=INK, lw=1.1, alpha=0.88, zorder=3)
            ax.scatter(*p[1:-1].T, color=INK, s=6, zorder=4)
            ax.scatter(*p[0], s=63, edgecolor=BLUE, facecolor="white", lw=2, zorder=5)
            ax.scatter(
                *p[-1],
                s=58,
                marker="X",
                color=BLUE,
                edgecolor="white",
                lw=0.75,
                zorder=6,
            )
            start = lo + np.array([0.045, 0.068]) * 2 * half
            ax.plot([start[0], start[0] + 1], [start[1]] * 2, lw=2, color=INK)
            ax.set_xlabel(
                f"Meals     A  {counts[0]}      B  {counts[1]}",
                labelpad=6,
                fontsize=10.5,
            )
            if not i:
                ax.set_ylabel(
                    ("All copies", "Nearest only")[j],
                    fontsize=12,
                    weight="bold",
                    labelpad=13,
                    color=INK,
                )
    handles = [
        Line2D(
            [],
            [],
            color=color,
            marker=styled,
            markerfacecolor=fill,
            linestyle="none",
            markersize=8,
            label=label,
        )
        for styled, label, color, fill in (
            ("o", "Nutrient A", TEAL, TEAL),
            ("o", "Nutrient B", ORANGE, ORANGE),
            ("o", "Fork", BLUE, "white"),
            ("X", "End", BLUE, BLUE),
        )
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="upper right",
        bbox_to_anchor=(0.984, 0.96),
        frameon=False,
    )
    finish(
        fig,
        root / "paths.png",
        "A dashed outline marks a removed source. Each scale bar spans one unit. The zoom is fixed within a column. These illustrative paths were chosen after measuring the aggregate results.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/tiles"))
    root = parser.parse_args().root
    torch.set_num_threads(1)
    plot(root)
    examples(root)
