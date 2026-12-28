"""Show inherited similarity, among-population variation and a functional test."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels


def plot(root):
    records = load(root / "summary.json")["records"]
    fig, (a, b, c) = panels(
        "When past experience selects for a lookalike",
        (
            "Inheritance over generations",
            "All 160 stable populations",
            "Change the observer's experience",
        ),
        height=5.82,
        width=16.25,
        bottom=0.284,
        left=0.06,
        space=0.34,
    )
    a.axhline(0, color=GRAY, lw=1)
    for k, label, color, style in (
        ("stable", "Stable", TEAL, "-"),
        ("changing", "Changing", ORANGE, "--"),
        ("reset", "Reset", BLUE, "-."),
        ("harmful", "Harmful", VIOLET, ":"),
        ("neutral", "Neutral", GRAY, "-"),
    ):
        y = np.array(
            [[u["visible"] for u in r["families"][k]["history"]] for r in records]
        )
        a.plot(
            y.mean(0),
            color=color,
            lw=2.4 if k == "stable" else 1.55,
            label=label,
            ls=style,
        )
    a.set(
        xlim=(0, len(y[0]) - 1),
        xticks=[0, 32, 64, 96, 128],
        ylabel="Mean similarity to reference",
        xlabel="Generation",
    )
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        frameon=False,
        ncol=5,
        fontsize=10,
    )
    for r in records:
        x = np.array(r["families"]["stable"]["visible"])
        y = np.array(r["tests"]["original"]["stable"]["hit"]) * 100
        b.scatter(x, y, s=21, alpha=0.75, lw=1, facecolors="none", edgecolors=TEAL)
    b.set(
        xlim=(-1.05, 1.08),
        ylim=(-5, 105),
        xticks=[-1, -0.5, 0, 0.5, 1],
        xlabel="Population mean similarity",
        ylabel="Contact in fresh lives (%)",
    )
    c.axhline(0, lw=1, color=GRAY)
    for i, k in enumerate(("original", "foreign", "reset", "other", "faster")):
        values = np.array(
            [
                np.mean(r["tests"][k]["stable"]["hit"])
                - np.mean(r["tests"][k]["neutral"]["hit"])
                for r in records
            ]
        )
        dots(
            c,
            i,
            values * 100,
            TEAL if i == 0 else ORANGE if i <= 2 else BLUE,
            spread=0.07,
        )
    c.set(
        xticks=range(5),
        xticklabels=[
            "Original",
            "Other\nmark",
            "Erase\nmemory",
            "Other\nbrain",
            "Faster",
        ],
        ylabel="Extra contact (percentage points)",
        xlim=(-0.56, 4.56),
    )
    c.tick_params(axis="x", labelsize=9.6)
    finish(
        fig,
        root.parent / "selection.png",
        "Similarity is the cosine between inherited and reference markings. In the center each dot represents one population. At right each open dot compares selected and neutral descendants for one fit.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/resemblance/evaluation"))
    plot(p.parse_args().root)
