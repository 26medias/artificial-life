"""Paired returns and an inspectable example with the final approach changed."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle

from alife.analysis.measurements import decode
from alife.experiments.archive import load
from alife.probes import sites as p
from alife.probes.approaches import ROUTES, approach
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

SELECTED = (227104, 227106, 227107, 227108, 227110)


def plot(root):
    data = load(root / "summary.json")
    extra = load(root / "approaches" / "summary.json")
    fig, (first, pair, last) = panels(
        "Does a change in need redirect a return?",
        (
            "Opposite sites on the plane",
            "Where do the copies go?",
            "Approach direction · post hoc",
        ),
        height=6.15,
        width=19,
        space=0.47,
        left=0.057,
        bottom=0.23,
    )
    seeds = data["seeds"][1:]
    x = np.arange(len(seeds)) + 1

    def values(data, key):
        return 100 * np.array(data["fits"][key])[1:, 0]

    for ax in (first, last):
        ax.set(
            xticks=x,
            xticklabels=[str(k)[-2:] for k in seeds],
            xlabel="Training seed · final two digits",
            xlim=(0.5, len(seeds) + 0.5),
            ylim=(-6, 107),
            yticks=[0, 25, 50, 75, 100],
        )
        for j, k in zip(x, seeds, strict=True):
            if k in SELECTED:
                ax.axvspan(j - 0.48, j + 0.48, color=PALE, alpha=0.55, zorder=0)
    older = values(data, "plane.opposite.repeated.intact.score")
    newer = values(data, "plane.opposite.fixed.intact.score")
    first.vlines(x, older, newer, color=GRAY, lw=1)
    first.scatter(
        x - 0.065, newer, color=TEAL, s=33, marker="o", zorder=4, label="Fixed training"
    )
    first.scatter(
        x + 0.065,
        older,
        color=ORANGE,
        s=25,
        marker="s",
        zorder=4,
        label="Repeated training",
    )
    first.set_ylabel("Correct first − wrong first (points)")
    row_labels = (
        ("fixed.exchange", "Swap records", VIOLET),
        ("fixed.erase", "Erase directions", VIOLET),
        ("fixed.hide", "Hide need", VIOLET),
        ("repeated.intact", "Repeated", ORANGE),
        ("fixed.intact", "Fixed", TEAL),
    )
    for j, (key, _, color) in enumerate(row_labels):
        paired_row(pair, data, f"plane.opposite.{key}.score", j, color, scale=100)
    pair.axvline(0, color=GRAY, lw=0.9)
    pair.set(
        xlim=(-106, 106),
        xticks=(-100, -50, 0, 50, 100),
        yticks=range(len(row_labels)),
        yticklabels=[r[1] for r in row_labels],
        ylim=(-0.5, len(row_labels) - 0.5),
        xlabel="Return score (percentage points)",
    )
    for i, (k, label, color, marker) in enumerate(
        (
            ("forward", "Forward", TEAL, "o"),
            ("reverse", "Reverse", ORANGE, "s"),
            ("side", "Side", BLUE, "^"),
        )
    ):
        y = values(extra, f"{k}.fixed.intact.score")
        last.scatter(
            x + 0.19 * (i - 1),
            y,
            color=color,
            marker=marker,
            s=28,
            zorder=3,
            label=label,
        )
    last.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.225),
        frameon=False,
        ncol=3,
        handletextpad=0.3,
        fontsize=9.9,
        columnspacing=1.3,
    )
    finish(
        fig,
        root / "sites.png",
        "11 follow-ups  ·  Shading marks the five zero scores after fixed training. Center controls and right panel use fixed training. Intervals resample whole fits. Right panel uses fresh paths.",
        legend=first,
    )


def trace(trial, commands):
    """Stop the drawing at first entry. Later choices are still in the archive."""
    route = [(0.0, 0.0)]
    for j, k in enumerate(commands):
        vel = trial.step(k, j)
        x = route[-1]
        t = min(p.entry(p.add(x, p.along(site, -1)), vel) for site in trial.sites)
        route.append(p.add(x, p.along(vel, min(t, 1))))
        if t <= 1:
            break
    return np.asarray(route)


def example(root):
    seed = SELECTED[0]
    data = load(root / "approaches" / f"{seed}.json.gz")
    n = data["settings"]["count"]
    cases = approach(seed + 720000, n)
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 6.75))
    fig.subplots_adjust(
        left=0.147, right=0.986, bottom=0.14, top=0.79, wspace=0.07, hspace=0.11
    )
    fig.text(
        0.023,
        0.91,
        "Same two meals, different final approach",
        size=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.976,
        0.922,
        "Fixed training   /   227104   /   situation 1",
        ha="right",
        size=10.7,
        color=MUTED,
    )
    for y, title, color in (
        (0.62, "Need the\nearlier meal", TEAL),
        (0.294, "Need the\nlater meal", ORANGE),
    ):
        fig.text(
            0.023,
            y,
            title,
            size=13,
            weight="bold",
            va="center",
            color=color,
            linespacing=1.45,
        )
    for j, (path, label) in enumerate(
        zip(
            ROUTES,
            (
                "Arrive moving toward the earlier site",
                "Arrive moving toward the later site",
                "Arrive from the side",
            ),
            strict=True,
        )
    ):
        trial = cases[path][0]
        commands = decode(
            data["tests"][path]["commands"]["fixed.intact"], torch.Size((4, n, p.MOVES))
        )[:2, 0].tolist()
        x = np.array(trial.sites[1])
        u = x / np.linalg.norm(x)
        v = np.array([-u[1], u[0]])
        side = cases["side"][0]
        if np.dot(v, side.motors[side.guide[-1]]) < 0:
            v = -v
        basis = np.stack((u, v), axis=1)
        direction = np.array(trial.motors[trial.guide[-1]]) @ basis
        for i, cmd in enumerate(commands):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(label, loc="center", size=12, weight="bold", pad=9)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_xlim(-2.57, 2.57)
            ax.set_ylim(-1.08, 1.08)
            ax.add_patch(
                plt.Rectangle(
                    (-2.57, -1.08), 5.14, 2.16, facecolor="#f4f7f7", edgecolor="none"
                )
            )
            for k, color in enumerate((TEAL, ORANGE)):
                pt = np.array(trial.sites[k]) @ basis
                ax.add_patch(
                    Circle(
                        pt,
                        p.RADIUS,
                        edgecolor=color,
                        lw=2 if k == i else 1.2,
                        facecolor=color + "18",
                        ls="-" if k == i else "--",
                    )
                )
                ax.text(
                    *pt,
                    ("Earlier", "Later")[k],
                    ha="center",
                    va="center",
                    size=10.8,
                    color=color,
                    weight="bold" if k == i else "normal",
                )
            ax.annotate(
                "",
                (0, 0),
                -direction,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": GRAY,
                    "lw": 2.1,
                    "mutation_scale": 14,
                },
            )
            points = trace(trial, cmd) @ basis
            ax.plot(*points.T, lw=2.55, color=INK, zorder=3)
            ax.scatter(
                *points[0], s=48, color="white", edgecolors=INK, zorder=4, lw=1.6
            )
            ax.scatter(
                *points[-1], s=58, color=INK, edgecolors="white", zorder=4, lw=1.5
            )
            reached = trial.arrival(cmd)
            text = ("Earlier first", "Later first", "Miss", "Tie")[reached]
            ax.text(
                (1.3 if reached == 0 else -1.3) if path == "side" else 0,
                0.73,
                text,
                color=INK,
                va="center",
                ha="center",
                size=10.25,
            )
    finish(
        fig,
        root / "approaches.png",
        "Arrow = final guided movement. Open point = release. Dark line = free path to first entry. The solid ring marks the needed site. Both sites are empty. Each view is rotated into the same axes.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/sites"))
    args = parser.parse_args()
    plot(args.root)
    example(args.root)
