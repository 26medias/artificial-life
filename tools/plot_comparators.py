"""Show the same starting world through four controllers, then all follow-ups."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Circle, FancyBboxPatch

from alife.analysis import comparators as a
from alife.experiments.archive import load
from alife.habitats.wayfinding import SCALE
from tools.figures import (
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

NAMES = {
    "feedforward": "Current inputs",
    "recurrent": "Recurrent",
    "lengths": "Distances only",
    "structured": "Distance + direction",
}


def journey(root):
    raw = load(root / "evaluation" / "227102.json.gz")
    cfg = a.Design(**raw["settings"]["design"])
    data = raw["records"]
    layout = a.h.w.board(data["layout"], a.PLANE, cfg)
    bounds, start, centers, vectors, noise = layout
    fig = plt.figure(figsize=(14.3, 6.3))
    fig.text(
        0.025,
        0.913,
        "Which brain would you choose after watching just 32 moves?",
        size=18.6,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.025,
        0.851,
        "Four creatures in the same world. The white dot marks the start. The arrow ends at move 32. The colored circles are the two food sources.",
        size=11.3,
        color=MUTED,
    )
    for j, (family, title) in enumerate(NAMES.items()):
        raw = data["lives"]["fixed." + family]["nearest"]
        commands = a.decode(raw["motor"], torch.Size([cfg.worlds, cfg.end])).T
        _, meals, *_ = a.h.tiles.reconstruct(commands, raw, "nearest", layout, a.PLANE)
        sites = (centers[0] + torch.tensor(raw["keep"][0]) * bounds - start[0]) / SCALE
        steps = vectors[0, commands[:32, 0]] + noise[:32, 0]
        points = torch.cat((torch.zeros(1, 2), steps.cumsum(0))) / SCALE
        offset = 0.015 + j * 0.245
        ax = fig.add_axes((offset, 0.32, 0.23, 0.45))
        ax.set(xlim=(-6.1, 6.7), ylim=(-4.4, 8.4), aspect="equal")
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (-6, -4.3),
                12.6,
                12.6,
                boxstyle="round,pad=0,rounding_size=.46",
                facecolor="#eef4f2",
                edgecolor="none",
            )
        )
        ax.set_title(title, fontsize=12.7, weight="bold", color=INK, pad=7)
        ax.plot(*points.T, lw=1.85, color=INK, alpha=0.74, marker=".", ms=2.9)
        for k, color in enumerate((TEAL, ORANGE)):
            ax.add_patch(Circle(sites[k], a.PLANE.radius, color=color, zorder=3))
        ax.scatter(0, 0, s=58, fc="white", ec=INK, lw=1.6, zorder=5)
        u, v = points[-2:].tolist()
        ax.annotate(
            "",
            xy=v,
            xytext=u,
            arrowprops={
                "arrowstyle": "-|>",
                "color": INK,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 14,
                "lw": 2.3,
            },
            zorder=6,
        )
        both = meals[:, 0].any(-1).nonzero().ravel()
        early = meals[:32, 0].sum(0)
        subtitle = (
            "Found "
            + ["neither food", "one food", "both foods"][int((early > 0).sum())]
        )
        middle = offset + 0.115
        fig.text(
            middle, 0.271, subtitle, ha="center", color=INK, weight="bold", size=11.6
        )
        t = fig.add_axes((offset + 0.011, 0.165, 0.208, 0.069))
        t.set(xlim=(-5, cfg.end + 5), ylim=(-0.5, 1.5))
        t.axis("off")
        t.axvspan(0, 32, fc="#d6e3df")
        for k, color in enumerate((TEAL, ORANGE)):
            loc = 1 - k
            ticks = meals[:, 0, k].nonzero().ravel() + 1
            t.hlines(loc, 1, cfg.end, color=PALE, lw=1.7)
            t.vlines(ticks, loc - 0.39, loc + 0.39, color=color, lw=1.15)
        fig.text(
            middle,
            0.108,
            f"Fed on {len(both)} of 768 moves",
            size=10.7,
            color=INK,
            ha="center",
        )
    finish(
        fig,
        root / "journey.png",
        "Each mark below the paths is a meal. Time runs from left to right, with the first 32 moves shaded. The last creature finds its first meal on move 550.  ·  Brain set 227102, world 1.",
    )


def plot(root):
    data = load(root / "evaluation" / "summary.json")
    fig, axes = panels(
        "Finding both foods once is easier than keeping both stores full",
        [
            "Ate both foods at least once",
            "Average level of the lower store, late in life",
        ],
        left=0.175,
        right=0.945,
        bottom=0.218,
        width=14.4,
        height=5.25,
        space=0.225,
    )
    colors = (GRAY, VIOLET, ORANGE, TEAL)
    for n, (ax, name, maximum) in enumerate(
        zip(axes, ("found", "late_reserve"), (100, 55), strict=True)
    ):
        ax.set(
            ylim=(-0.55, 3.55),
            xlim=(-2, maximum),
            yticks=list(range(4)),
            xlabel="Share of lives (%)" if n == 0 else "Percent of capacity",
        )
        ax.set_yticklabels(
            [""] * 4 if n else NAMES.values(), fontsize=11, color=INK, weight="bold"
        )
        ax.grid(axis="y", visible=False)
        for j, ((family, _), color) in enumerate(
            zip(NAMES.items(), colors, strict=True)
        ):
            key = f"nearest.fixed.{family}.{name}"
            paired_row(ax, data, key, j, color, scale=100, spread=0.26)
            val = 100 * data["estimates"][key]["mean"][-1]
            label = f"{val:.3f}%" if val < 1 else f"{val:.1f}%"
            ax.text(
                1.02,
                j,
                label,
                transform=ax.get_yaxis_transform(),
                weight="bold",
                size=10.5,
                color=color,
                va="center",
            )
    finish(
        fig,
        root / "comparators.png",
        "Open dots show 11 training runs. Filled dots mark their mean. Bars give 95% intervals across runs. Each food came from one source.",
    )
    columns = ("found", "late_both", "late_supplied", "late_reserve")
    with (root / "scores.csv").open("w", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(
            [
                "seed",
                "training",
                "brain",
                "test",
                *columns,
                "opposite_score",
                "diagonal_score",
            ]
        )
        for i, seed in enumerate(data["seeds"]):
            if seed in data["development"]:
                continue
            for train in ("fixed", "repeated", "none"):
                for name in NAMES if train != "none" else ("uniform",):
                    key = f"{train}.{name}" if train != "none" else name
                    for habitat in ("nearest", "repeated"):
                        measures = [
                            100 * data["fits"][f"{habitat}.{key}.{m}"][i][-1]
                            for m in columns
                        ]
                        scores = (
                            [
                                100 * data["fits"][f"{shape}.{key}.intact.score"][i][-1]
                                for shape in a.PROBES
                            ]
                            if train != "none"
                            else ["", ""]
                        )
                        writer.writerow(
                            [seed, train, name, habitat, *measures, *scores]
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/comparators"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    journey(args.root)
    plot(args.root)
