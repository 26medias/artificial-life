"""Distinguish transmission from local agreement along the same chains."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    data = load(root / "summary.json")
    groups = data["statistics"]
    fig, (a, b, c) = panels(
        "Does a preference outlast its source?",
        (
            "Preference through 16 transfers",
            "Same material as the last neighbor",
            "If own depletion becomes invisible",
        ),
        width=16.05,
        height=5.74,
        bottom=0.26,
        left=0.059,
        space=0.30,
    )
    x = np.arange(1, 17)
    for k, color, name, style in (
        ("intact", TEAL, "Intact", "-"),
        ("hidden", ORANGE, "Own depletion hidden", "--"),
        ("broken", BLUE, "Transfer 5 blocked", ":"),
    ):
        row = groups["field"]["means"][k]
        for ax, values in ((a, row["probability"][1:]), (b, row["repeat"])):
            ax.plot(
                x,
                100 * np.array(values),
                lw=2,
                ls=style,
                ms=4,
                marker="o",
                label=name,
                color=color,
            )
    for ax in (a, b):
        ax.set(xticks=[1, 4, 8, 12, 16], xlabel="Transfer number", xlim=(0.7, 16.3))
        ax.axvline(5, color=GRAY, lw=0.9, ls="--")
    a.set(ylim=(44, 104), ylabel="Probability of founder’s preference (%)")
    b.set(ylim=(18, 105), ylabel="First choice repeats previous last (%)")
    for j, (key, color) in enumerate(
        (("field", TEAL), ("hybrid", BLUE), ("recurrent", ORANGE), ("mixed", VIOLET))
    ):
        v = np.array([r[key]["hidden"]["probability"][-1] for r in data["fits"]])
        dots(c, j, 100 * v, color, spread=0.09)
    c.axhline(50, color=GRAY, lw=1, ls=":")
    c.set(
        xticks=range(4),
        xticklabels=["Field\nmemory", "Hybrid", "Recurrent", "Mixed"],
        xlim=(-0.5, 3.5),
        ylim=(44, 101),
        ylabel="Founder preference at transfer 16 (%)",
    )
    c.tick_params(axis="x", labelsize=9.7)
    finish(
        fig,
        root / "chains.png",
        "Left and center use the field memory policy. After the break, neighbors agree again but the founder’s preference is lost. Right shows six fits or six rotations and their means.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/chains"))
    plot(p.parse_args().root)
