"""Show constraints, timing and the change in net energy across a life."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    report = load(root / "summary.json")
    home = report["scenes"]["home"]
    rows = home["stats"]
    fig, (a, b, c) = panels(
        "Which action should receive credit?",
        (
            "First 128 decisions",
            "What if the timing changes?",
            "What if both can learn?",
        ),
        height=5.55,
        width=15.2,
        bottom=0.26,
        left=0.061,
        space=0.34,
    )
    for family, label, color, marker in (
        ("lottery", "Fixed lottery", GRAY, "o"),
        ("split", "Fixed split", BLUE, "s"),
    ):
        means = [
            1000 * rows[family + "_" + str(i)]["net"]["early"][0] for i in range(11)
        ]
        a.plot(
            np.arange(11) * 10,
            means,
            color=color,
            marker=marker,
            ms=4.5,
            lw=1.8,
            label=label,
        )
    levels = np.array(rows["leaky"]["net"]["early"]) * 1000
    a.axhspan(levels.min(), levels.max(), color=TEAL, alpha=0.11)
    a.axhline(levels.mean(), color=TEAL, lw=2.1, label="Learned timing")
    a.set(
        xticks=[0, 20, 40, 60, 80, 100],
        ylabel="Net per tick × 1,000",
        xlabel="Fixed share for movement (%)",
    )
    b.axhline(0, color=GRAY, lw=1)
    targets = (
        "delay",
        "block_uniform",
        "block_outside",
        "block_change",
        "block_commands",
        "block_prediction",
    )
    for i, key in enumerate(targets):
        delta = np.array(home["effects"]["early"][key]["differences"])
        dots(b, i, -1000 * delta, ORANGE if not i else VIOLET, spread=0.08)
    b.set(
        xticks=range(len(targets)),
        xticklabels=("Delay", "Uniform", "Field", "Energy", "Actions", "Value"),
        xlim=(-0.47, len(targets) - 0.53),
        ylabel="Net change per tick × 1,000",
        xlabel="Intervention in first 128 decisions",
    )
    b.tick_params(axis="x", labelsize=9.2, rotation=22)
    for key, name, color, marker in (
        ("leaky", "Learned timing", TEAL, "o"),
        ("independent", "Unrestricted", VIOLET, "s"),
        ("both", "Always both", ORANGE, "D"),
        ("split_4", "Fixed 40% split", BLUE, "^"),
    ):
        x = np.array(rows[key]["curves"]["net"]) * 1000
        c.plot(
            np.arange(1, 5), x, color=color, lw=2.05, marker=marker, ms=5, label=name
        )
    c.set(
        xticks=[1, 2, 3, 4], xlabel="128-decision period", ylabel="Net per tick × 1,000"
    )
    c.legend(frameon=False, loc="best", fontsize=9.5)
    finish(
        fig,
        root.parent / "credit.png",
        "The shaded band spans eight fits. Middle panel shows each fit (open dots) and mean (solid). Delay shifts updates within each period. Uniform spreads attention equally. Other labels mark removed inputs.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/credit/evaluation"))
    plot(p.parse_args().root)
