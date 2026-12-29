"""Show the recorded paths and how the score changed for each of 24 brains."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyBboxPatch

from alife.analysis.measurements import decode
from alife.experiments.archive import load
from alife.probes.approaches import approach
from alife.probes.sites import MOVES, RADIUS
from tools.figures import GRAY, INK, MUTED, ORANGE, PALE, TEAL, finish
from tools.plot_sites import trace

EXAMPLE = 317106
METRICS = (
    "aligned.intact",
    "side.intact",
    "side-aligned",
    "aligned.travel",
    "aligned.flag",
    "aligned.both",
    "side.travel",
    "side.flag",
    "side.both",
)


def arrivals(root):
    data = load(root / "evaluation" / f"{EXAMPLE}.json.gz")
    cfg = data["settings"]
    trials = approach(cfg["world_seed"], cfg["worlds"])
    items = [
        ("forward.intact", "Arrive moving left", "Both keep going left."),
        ("side.intact", "Arrive moving up", "Each finds the site it needs."),
        (
            "forward.side.travel",
            "Move left, report moving up",
            "The two copies now split.",
        ),
    ]
    side = trials["side"][0]
    x = np.array(side.sites[1])
    y = np.array(side.motors[side.guide[-1]])
    frame = np.column_stack((x / np.linalg.norm(x), y / np.linalg.norm(y)))
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.45))
    fig.subplots_adjust(
        left=0.124, right=0.982, top=0.755, bottom=0.2, wspace=0.06, hspace=0.04
    )
    fig.text(
        0.025,
        0.913,
        "Can the direction of arrival hide a response to hunger?",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.025,
        0.847,
        "One brain, two copies. The circles mark the places where the swimmer used to eat. Both places are now empty.",
        fontsize=11.4,
        color=MUTED,
    )
    colors = [TEAL, ORANGE]
    for i, title in enumerate(("Needs A", "Needs B")):
        fig.text(
            0.02,
            [0.609, 0.33][i],
            title,
            color=colors[i],
            size=13,
            weight="bold",
            va="center",
        )
    for col, (key, title, caption) in enumerate(items):
        trial = trials[key.split(".")[0]][0]
        cmds = decode(data["commands"][key], torch.Size((4, cfg["worlds"], MOVES)))[
            :2, 0
        ].tolist()
        arriving = np.array(trial.motors[trial.guide[-1]]) @ frame
        axes[0, col].set_title(title, size=13, color=INK, weight="bold", pad=10)
        for row, cmd in enumerate(cmds):
            ax = axes[row, col]
            ax.set(aspect="equal", xlim=(-2.45, 2.45), ylim=(-1.12, 1.12))
            ax.axis("off")
            ax.add_patch(
                FancyBboxPatch(
                    (-2.4, -1.1),
                    4.8,
                    2.2,
                    boxstyle="round,pad=0,rounding_size=.13",
                    fc="#f3f7f6",
                    ec="none",
                )
            )
            for j, pos in enumerate(trial.sites):
                p = np.asarray(pos) @ frame
                ax.add_patch(
                    Circle(
                        p,
                        RADIUS,
                        ec=colors[j],
                        fc=colors[j] + "1b" if row == j else "#ffffff",
                        ls="-" if j == row else "--",
                        lw=2 if j == row else 1,
                    )
                )
                ax.text(
                    *p,
                    "AB"[j],
                    ha="center",
                    va="center",
                    color=colors[j],
                    weight="bold",
                    size=14,
                )
            ax.annotate(
                "",
                xy=(0, 0),
                xytext=-arriving,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": GRAY,
                    "lw": 2,
                    "mutation_scale": 15,
                },
            )
            route = trace(trial, cmd) @ frame
            ax.plot(*route.T, zorder=3, lw=2.7, color=INK)
            ax.scatter(
                *route[0], s=53, facecolor="white", edgecolor=INK, lw=1.5, zorder=4
            )
            ax.scatter(
                *route[-1], s=65, facecolor=INK, edgecolor="white", lw=1.2, zorder=4
            )
            if trial.arrival(cmd) != (0 if col == 0 else row):
                raise ValueError("Check the recorded example")
        axes[1, col].text(
            0.5,
            -0.16,
            caption,
            transform=axes[1, col].transAxes,
            ha="center",
            color=INK,
            size=10.9,
        )
    finish(
        fig,
        root / "approach.png",
        "Gray arrow = actual arrival. Dark line = movement from release to first entry. The right column changes only the movement reading for the first choice.     Brain 317106, situation 1.",
    )


def plot(root):
    summary = load(root / "evaluation" / "summary.json")
    scores = {
        name: 100 * np.asarray(summary["fits"][name + ".score"])[:, 0]
        for name in METRICS
    }
    with (root / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["brain", *scores])
        writer.writerows(zip(summary["seeds"], *scores.values(), strict=True))
    fig, axes = plt.subplots(2, 1, figsize=(13.1, 7.9))
    fig.subplots_adjust(left=0.08, right=0.979, top=0.818, bottom=0.125, hspace=0.45)
    fig.text(
        0.023,
        0.922,
        "One change to the first choice almost reproduces the effect",
        size=16.6,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.023,
        0.87,
        "A higher score means a stronger preference for the site that would meet the swimmer’s current need.",
        fontsize=11.6,
        color=MUTED,
    )
    x = np.arange(1, 25)
    baseline = scores["aligned.intact"]
    for ax, other, title, label in zip(
        axes,
        ["side.intact", "aligned.travel"],
        [
            "Change the actual arrival",
            "Keep the arrival, change the motion reading once",
        ],
        ["From the side", "Side reading only"],
        strict=True,
    ):
        v = scores[other]
        ax.set_title(title, size=12, loc="left", pad=11, weight="bold", color=INK)
        ax.set(
            xticks=x,
            xticklabels=[f"{n:02d}" for n in x],
            xlim=(0.4, 24.6),
            ylim=(-6, 108),
            yticks=[0, 25, 50, 75, 100],
        )
        ax.grid(axis="y", color=PALE, linewidth=0.9)
        ax.set_axisbelow(True)
        ax.set_ylabel("Score (points)", color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(PALE)
        ax.tick_params(length=0, pad=6, colors=MUTED)
        ax.vlines(x, baseline, v, color="#829b9f", lw=1.6)
        ax.scatter(
            x - 0.055, baseline, s=35, c=ORANGE, marker="s", zorder=3, label="Aligned"
        )
        ax.scatter(x + 0.055, v, s=40, c=TEAL, marker="o", zorder=3, label=label)
        ax.legend(
            frameon=False,
            ncol=2,
            loc="lower right",
            bbox_to_anchor=(1.01, 1),
            borderaxespad=0,
            handletextpad=0.25,
            columnspacing=1,
        )
    axes[1].set_xlabel(
        "Brain number (last two digits of the training seed)", labelpad=9, color=MUTED
    )
    finish(
        fig,
        root / "heading.png",
        "Each column shows one brain averaged over 512 situations, both food assignments and both needs. Score = percent correct minus percent wrong. Brain 15 reverses the pattern.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/heading"))
    root = p.parse_args().root
    arrivals(root)
    plot(root)
