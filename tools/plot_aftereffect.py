"""Separate the size of a motor change from its consistency in direction."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels


def plot(root):
    data = load(root / "summary.json")
    estimates = data["main"]["estimates"]
    fig, (left, middle, right) = panels(
        "What remains after an approach stops?",
        ("A new surface appears", "Three empty frames", "Does the body move less?"),
        width=15.3,
        height=5.5,
        left=0.065,
        bottom=0.26,
        space=0.365,
    )
    times = np.arange(len(data["delays"]))
    fits = [
        load(root / f"history-{s}.json.gz")["statistics"] for s in data["seeds"][1:]
    ]
    seeds = [str(s)[-2:] for s in data["seeds"][1:]]
    x = np.arange(len(fits))
    for name, color, marker, label in (
        ("total", TEAL, "o", "Total"),
        ("regulation", ORANGE, "s", "Regulator replay"),
        ("no_binding", BLUE, "^", "Associations muted"),
    ):
        key = f"new.{name}.interaction.magnitude"
        y = estimates["history." + key]
        left.plot(times, y["mean"], marker=marker, color=color, lw=2, label=label)
        middle.scatter(
            x, [r[key][2] for r in fits], color=color, marker=marker, s=37, zorder=3
        )
        v = [r[f"new.{name}.interaction.active"][2] * 100 for r in fits]
        right.scatter(x, v, color=color, marker=marker, s=37, zorder=3)
    left.set(
        yscale="log",
        xticks=times,
        xticklabels=data["delays"],
        xlabel="Empty frames before the new surface",
        ylabel="Mean interaction magnitude",
    )
    middle.set(yscale="log", ylabel="Interaction magnitude")
    for ax in (middle, right):
        ax.set(
            xticks=x,
            xticklabels=seeds,
            xlabel="Last digits of actor seed",
            xlim=(-0.45, len(fits) - 0.55),
        )
        ax.grid(axis="x", visible=False)
    right.axhline(0, color=GRAY, lw=1)
    right.set(ylabel="Signed movement change (points)")
    finish(
        fig,
        root / "aftereffect.png",
        "Four-image controllers after an approach versus a retreat. Subtract the response after gain from the response after injury. The first two axes use logarithmic scales.",
        legend=left,
        columns=3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/aftereffect"))
    plot(**vars(parser.parse_args()))
