"""Show hunger across seven brains, the range hidden by the mean and contact delay."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from tools.figures import BLUE, GRAY, INK, MUTED, ORANGE, TEAL, finish, panels
from tools.firefly_report import ENERGIES, NETS, OUT, WORLDS, read


def plot(root=OUT):
    data = json.loads((root / "summary.json").read_text())
    estimates = data["contacts"]
    fig, (a, b) = panels(
        "Would you swim back to a light that stung you?",
        [
            "How often did the swimmer reach the light?",
            "Same sting, same hunger, different brains",
        ],
        left=0.064,
        bottom=0.29,
        width=13.8,
        height=6.55,
        space=0.24,
    )
    for prefix, color, marker, label in [
        ("food_same", TEAL, "o", "Gave food"),
        ("sting_same", ORANGE, "s", "Stung"),
        ("sting_new", BLUE, "^", "Stung, new color"),
        ("sting_hidden", GRAY, "x", "Stung, recall hidden"),
    ]:
        a.plot(
            ENERGIES,
            [estimates[f"{prefix}_{e}"] for e in ENERGIES],
            lw=2.1,
            color=color,
            ls="--" if color in (BLUE, GRAY) else "-",
            marker=marker,
            ms=7.5,
            mfc="white",
            mew=1.8,
            label=label,
        )
    a.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    a.set_ylim(-4, 106)
    a.set_xticks(ENERGIES, [f"{e}%" for e in ENERGIES])
    a.set_xlabel("Energy when the light returns")
    fig.legend(
        frameon=False, ncols=4, loc="center", bbox_to_anchor=(0.5, 0.117), fontsize=10.3
    )
    n = len(WORLDS)
    counts = [data["networks"][str(i)]["contacts"]["sting_same_22"] for i in NETS[1:]]
    for j, c in enumerate(counts):
        b.barh(j, 100, color="#e6eff0", height=0.55)
        b.barh(j, 100 * c / n, color=ORANGE, height=0.55)
        b.text(
            102,
            j,
            f"{c} / {n}",
            va="center",
            ha="left",
            fontsize=10.5,
            weight="bold",
            color=INK,
        )
    b.set_xlim(0, 123)
    b.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    b.set_yticks(range(7), [f"Brain {chr(65 + j)}" for j in range(7)])
    b.invert_yaxis()
    b.set_xlabel("Reached the original light at 22% energy")
    b.spines["left"].set_visible(False)
    b.set_xticks([0, 25, 50, 75, 100])
    b.grid(axis="y", visible=False)
    finish(
        fig,
        root / "firefly.png",
        "Each brain saw 256 returns at each setting. Left, average over seven training runs. Right, the seven individual results. At 65% energy, none reached the original light after a sting.",
    )

    fig, axes = panels(
        "Even when both reach the light, who arrives first?",
        ["Familiar light", "New color", "Recall hidden"],
        left=0.092,
        width=13.5,
        height=5.7,
        space=0.16,
        bottom=0.23,
    )
    records = [r for n in NETS[1:] for r in read(root / "returns" / f"{n}.json", n)]
    for i, (ax, key) in enumerate(zip(axes, ("same", "new", "hidden"), strict=True)):
        pairs = [
            (r["food_" + key + "_22"][0], r["sting_" + key + "_22"][0]) for r in records
        ]
        pairs = [(a, b) for a, b in pairs if a and b]
        times, counts = np.unique(np.array(pairs), axis=0, return_counts=True)
        x, y = times.T / 12
        ax.plot([1.51, 4.08], [1.51, 4.08], color=MUTED, ls="--", lw=1.3, zorder=1)
        ax.scatter(
            x,
            y,
            s=11 + 16 * counts**0.65,
            alpha=0.8,
            color=[ORANGE if b > a else BLUE if b < a else TEAL for a, b in times],
            edgecolors="white",
            lw=0.55,
            zorder=2,
        )
        ax.set_xlim(1.55, 4.1)
        ax.set_ylim(1.55, 4.1)
        ax.set_xticks([2, 2.5, 3, 3.5, 4])
        ax.set_yticks([2, 2.5, 3, 3.5, 4])
        ax.set_xlabel("Time to light if fed before (s)")
        if i == 0:
            ax.set_ylabel("Time to light if stung before (s)")
        else:
            ax.tick_params(labelleft=False)
        note = data["timing"][key]
        n_first = note["earlierAfterFood"] if not i else note["sameStep"]
        title = "Fed swimmer first" if not i else "Same step"
        ax.text(
            0.96,
            0.09,
            f"{title}\n{n_first:,} / {len(pairs):,}",
            color=ORANGE if not i else TEAL,
            weight="bold",
            ha="right",
            transform=ax.transAxes,
        )
    finish(
        fig,
        root / "delay.png",
        "At 22% energy, when both arrived. Larger dots mean more pairs. Above the line the fed swimmer arrived first. Below it the stung swimmer arrived first.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    plot(p.parse_args().root)
