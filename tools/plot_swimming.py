"""Show training survival and the changing value of the same warning."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools import figures as f
from tools.swimming_report import ROOT, analyze


def plot(root=ROOT):
    _, _, _, data = analyze(load(root / "trials.json.gz"))
    fig, (a, b) = f.panels(
        "Can an escape fool us?",
        (
            "Swimmers last longer in training",
            "The value of the warning changes in the pond",
        ),
        width=13.55,
        height=5.6,
        left=0.076,
        right=0.971,
        bottom=0.216,
        space=0.265,
    )
    stages = data["stages"]
    updates = np.array([s["updates"] for s in stages])
    a.plot(
        updates[1:],
        [s["alive"] for s in stages[1:]],
        marker="o",
        c=f.BLUE,
        lw=2.6,
        zorder=4,
    )
    a.set_ylim(0, 64)
    a.set_yticks([0, 16, 32, 48, 64])
    a.set_ylabel("Steps alive, out of 64")
    a.annotate(
        "39.0 steps",
        (400, 39.01),
        xytext=(395, 26),
        ha="center",
        color=f.BLUE,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": f.BLUE, "lw": 1.2},
    )
    a.annotate(
        "49.7 steps",
        (1200, 49.74),
        xytext=(1040, 58),
        ha="center",
        color=f.BLUE,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": f.BLUE, "lw": 1.2},
    )
    b.set_xlim(-30, 1230)
    b.axvspan(470, 630, color="#e4f2e4", zorder=0)
    for k, c, m, name, area in [
        ("a", f.TEAL, "o", "Remember", 8.5),
        ("b", f.ORANGE, "s", "Forget", 5.5),
    ]:
        b.plot(
            updates,
            [100 * s[k] / (7 * 256) for s in stages],
            label=name,
            marker=m,
            color=c,
            lw=2.5,
            ms=area,
            zorder=4,
        )
    b.set_ylabel("Escapes in an isolated return (%)")
    b.set_ylim(-4, 105)
    b.set_yticks(range(0, 101, 20))
    b.annotate(
        "Every copy escapes",
        (550, 99),
        xytext=(550, 32),
        ha="center",
        color=f.INK,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": f.INK, "lw": 1.1},
        bbox={"facecolor": "white", "alpha": 0.95, "edgecolor": "none", "pad": 1},
    )
    for ax in (a, b):
        ax.set_xlim(-25, 1225)
        ax.set_xticks(range(0, 1201, 200))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Training updates")
    f.finish(
        fig,
        root / "swimming.png",
        "Each point covers seven trained networks. Left   Mean over the last 25 updates.     Right   Same 256 ponds per network, keep or remove the bite entry.",
        legend=b,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    plot(parser.parse_args().root)
