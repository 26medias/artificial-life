"""Separate first success, later frequency and persistence of a family."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, VIOLET, dots, finish, panels

CONDITIONS = (
    ("copy", "Exact copy", GRAY, "o"),
    ("ordinary", "Original", TEAL, "s"),
    ("double", "Double", ORANGE, "^"),
)


def plot(root):
    report = load(root / "summary.json")
    rows = report["families"]
    stats = report["statistics"]
    fig, (a, b, c) = panels(
        "Which populations discover a lookalike?",
        (
            "First generation with 16 contacts",
            "Fresh lives after selection",
            "Who descends from the first?",
        ),
        width=15.35,
        height=5.6,
        bottom=0.27,
        left=0.062,
        space=0.32,
    )
    for k, label, color, marker in CONDITIONS:
        t = np.array([r[k]["512"]["major_date"] for r in rows]).flatten()
        cdf = (np.arange(512)[:, None] >= t) & (t >= 0)
        for year in (128, 512):
            pivot = np.array([r[k][str(year)]["major"] for r in rows]).flatten()
            if not np.array_equal(cdf[year - 1], pivot):
                raise ValueError("The plotted curve and the observed census differ")
        a.step(
            range(1, 513), cdf.sum(-1), where="post", lw=2.15, color=color, label=label
        )
        for i, year in enumerate((128, 512)):
            m = stats[f"{k}_{year}"]
            x = 100 * np.array(m["high"]["by_fit"])
            y = 100 * np.array(m["rate"]["by_fit"])
            b.scatter(x, y, s=25, facecolors="none", edgecolors=color, alpha=0.75)
            if i == 0:
                origin = (x.mean(), y.mean())
            else:
                b.annotate(
                    "",
                    xy=(x.mean(), y.mean()),
                    xytext=origin,
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.7},
                )
            b.scatter(x.mean(), y.mean(), s=65, color=color, marker=marker, zorder=4)
    a.axvline(128, color=GRAY, ls=":", lw=1)
    a.set(
        xlim=(0, 512),
        ylim=(-3, 163),
        xticks=[0, 128, 256, 384, 512],
        xlabel="Generations completed",
        ylabel="Populations reaching half (of 160)",
    )
    b.set(
        xlim=(0, 105),
        ylim=(0, 100),
        xlabel="Populations above 50% (%)",
        ylabel="Contact rate (%)",
    )
    b.text(3, 92, "128 → 512 generations", color=GRAY, fontsize=10)
    c.axhline(0, lw=1, color=GRAY)
    for i, k in enumerate(("lineage", "share", "high", "rate")):
        v = report["comparisons"]["ordinary_minus_miss"][k]
        dots(
            c,
            i,
            np.array(v["differences"]) * 100,
            VIOLET if i < 2 else BLUE,
            spread=0.075,
        )
    c.set(
        xticks=range(4),
        xticklabels=[
            "Any\ndescent",
            "Share of\noffspring",
            "Above\n50%",
            "Contact\nrate",
        ],
        ylabel="Effect of first advantage (points)",
        xlim=(-0.5, 3.5),
    )
    c.tick_params(axis="x", labelsize=9.6)
    finish(
        fig,
        root / "discovery.png",
        "The first two panels compare mutation sizes. At right, one generation of selection changes the ancestry of generation 128. Open points are individual observers. Filled points are means.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/discovery"))
    plot(p.parse_args().root)
