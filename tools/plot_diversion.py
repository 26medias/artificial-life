"""Trace a creature's own journey and show how often its course changes."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from alife.analysis import diversion as a
from alife.experiments.archive import load
from alife.habitats.wayfinding import SCALE, SPACES
from tools.figures import GRAY, INK, MUTED, ORANGE, PALE, TEAL, finish, panels

# Illustrative example selected for its different outcomes. Zero-based indices.
BRAIN, WORLD, FORK = 317106, 78, 2
METRICS = (
    "lives",
    "opportunities",
    "intact.own_first",
    "intact.swap_first",
    "intact.both",
    "intact.score",
    "intact.benefit",
    "omit.own_first",
    "omit.swap_first",
    "omit.score",
    "hide.score",
    "erase.score",
)


def example(root):
    """Return positions relative to the choice, rotated to put food A on the right."""
    data = load(root / f"{BRAIN}.json.gz")["records"]["plane"]
    terrain = SPACES["plane"]
    paths = a.reconstruct(data, terrain)
    if not paths.eligible[FORK, WORLD]:
        raise ValueError("Expected the opportunity to be eligible")
    layout = data["layout"]
    bounds, birth, sites, vectors, drift = a.w.board(layout, terrain, a.DESIGN)
    sites = sites[WORLD] + torch.tensor(layout["keep"][WORLD]) * bounds
    move = vectors[WORLD, paths.motor[..., WORLD]] + drift[:, WORLD].view(-1, 8, 1, 2)
    start = birth[WORLD] + move[:FORK, :, 0].sum((0, 1))
    axis = (sites[0] - sites[1]).double()
    u = axis / axis.norm()
    frame = torch.stack([u, torch.stack([-u[1], u[0]])], dim=1)
    centers = (sites - start).double() @ frame / SCALE
    curves = []
    for arm in (("intact", "own"), ("intact", "swap"), ("omit", "swap")):
        j = a.ARMS.index(arm)
        levels = paths.prefix[FORK, WORLD]
        if arm[1] == "swap":
            levels = levels.flip(0)
        stores = torch.cat([levels.unsqueeze(0), paths.reserves[FORK, :, j, WORLD]])
        entries = paths.meals[FORK, :, j, WORLD].nonzero()
        first, meal = map(int, entries[0])
        track = move[FORK, : first + 1, j].cumsum(0).double() @ frame / SCALE
        points = torch.cat([torch.zeros(1, 2), track])
        curves.append((stores.numpy(), points.numpy(), first + 1, meal))
    return centers.numpy(), terrain.radius, curves


def story(root):
    sites, radius, cases = example(root)
    fig = plt.figure(figsize=(13.6, 6.45))
    fig.text(
        0.026,
        0.911,
        "What if the next meal you need suddenly changes?",
        size=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.026,
        0.852,
        "The creature has just left B. We pause after 16 moves and play three possible futures from the same position.",
        size=11.8,
        color=MUTED,
    )
    labels = [
        "Keep the original need",
        "Swap the two reserves",
        "Swap and hide the last step¹",
    ]
    for col, (stores, track, hit, meal) in enumerate(cases):
        x = 0.023 + col * 0.325
        needed = stores[0].argmin()
        tint = TEAL if needed == meal else ORANGE
        fig.text(x + 0.005, 0.766, labels[col], color=INK, size=13.1, weight="bold")
        fig.text(
            x + 0.005,
            0.706,
            f"Needs {'AB'[needed]}    ·    A holds {stores[0, 0]}/16    ·    B holds {stores[0, 1]}/16",
            color=MUTED,
            size=11.3,
        )
        ax = fig.add_axes((x, 0.39, 0.305, 0.274))
        ax.set(aspect="equal", xlim=(-1.6, 2.1), ylim=(-0.77, 0.77))
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (-1.56, -0.74),
                3.62,
                1.48,
                boxstyle="round,pad=0,rounding_size=.12",
                fc="#f2f6f5",
                ec="none",
            )
        )
        for j, pos in enumerate(sites):
            color = TEAL if j == needed else GRAY
            ax.add_patch(
                Circle(
                    pos,
                    radius,
                    fc="#d7f3e7" if j == needed else "#e3eaec",
                    ec=color,
                    lw=1.6,
                    ls="-" if j == needed else "--",
                )
            )
            ax.text(
                *pos + [0, 0.317],
                "AB"[j],
                color=color,
                size=13,
                weight="bold",
                ha="center",
                va="center",
            )
        ax.plot(*track.T, "-", color=INK, lw=2.5, zorder=4)
        ax.scatter(*track.T, s=45, fc="white", ec=INK, lw=1.7, zorder=6)
        ax.scatter(0, 0, s=95, fc=INK, ec=INK, zorder=7)
        ax.text(0, -0.31, "Start", color=MUTED, ha="center", size=10)
        d = track[-1] - track[-2]
        d = d / np.linalg.norm(d)
        v = np.array([-d[1], d[0]])
        p = track[-1]
        ax.add_patch(
            Polygon(
                [p + 0.082 * d, p - 0.10 * d + 0.084 * v, p - 0.10 * d - 0.084 * v],
                color=tint,
                zorder=8,
            )
        )
        which = "Needed food" if needed == meal else "Other food first"
        fig.text(
            x + 0.005,
            0.36,
            f"{which}   ·   {'AB'[meal]} on move {hit}",
            color=tint,
            size=12.4,
            weight="bold",
        )
        ax = fig.add_axes((x + 0.044, 0.131, 0.245, 0.176))
        ax.set(xlim=(-0.25, 8.25), ylim=(-1, 17), xticks=range(9), yticks=[0, 8, 16])
        ax.set_yticklabels(["Empty", "½", "Full"])
        ax.tick_params(labelsize=9.1, length=0, pad=5, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", color=PALE)
        ax.set_axisbelow(True)
        low = stores.min(axis=1)
        ax.fill_between(range(9), 0, low, alpha=0.1, color=tint)
        ax.plot(low, marker="o", ms=4.6, color=tint, lw=2)
    finish(
        fig,
        root / "journey.png",
        "Charts show the lower reserve after each move. Maps stop at the end of the first move with food.   ¹ We hide two signals for one decision.",
    )


def plot(root):
    data = load(root / "summary.json")
    offset = len(data["development"])

    def scores(k):
        return np.asarray(data["fits"]["plane." + k][offset:]).ravel() * 100

    fig, axes = panels(
        "A familiar direction helps on ordinary trips. What if hunger changes?",
        ["Ordinary trip", "After swapping the reserves"],
        left=0.085,
        right=0.962,
        bottom=0.242,
        space=0.29,
        height=5.7,
    )
    for ax, key, color in zip(
        axes, ("own_first", "swap_first"), (ORANGE, TEAL), strict=True
    ):
        y = np.array([scores(f"{c}.{key}") for c in ("intact", "omit")])
        ax.set(
            xlim=(-0.23, 1.25),
            ylim=(0, 105),
            xticks=(0, 1),
            yticks=[0, 25, 50, 75, 100],
        )
        ax.set_xticklabels(["All signals", "Hide last step once"])
        ax.set_ylabel("Needed food first (%)")
        ax.plot([0, 1], y, color=GRAY, lw=0.95, alpha=0.42, marker=".", ms=4)
        avg = y.mean(1)
        ax.plot([0, 1], avg, color=color, lw=3.7, marker="o", ms=8)
        for i, v in enumerate(avg):
            ax.text(
                i + (-0.038 if i == 0 else 0.038),
                v,
                f"{v:.1f}%",
                ha="right" if i == 0 else "left",
                va="center",
                color=color,
                weight="bold",
                size=11.2,
            )
    finish(
        fig,
        root / "diversion.png",
        "Thin lines follow 24 trained brains on a plane. Thick lines show their mean. We hide the last command and movement only while scoring the first choice.",
    )
    with (root / "scores.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["brain", "body", *METRICS])
        for i, seed in enumerate(data["seeds"][offset:], offset):
            for body in SPACES:
                counts = [data["fits"][body + "." + key][i][0] for key in METRICS]
                writer.writerow(
                    [seed, body, *map(int, counts[:2]), *(x * 100 for x in counts[2:])]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/diversion"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    story(args.root)
    plot(args.root)
