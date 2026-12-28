"""How self and partner sensing during evolution shape cross-transmission."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels

PATHS = ("neither", "own", "other", "both")
LABELS = ("Neither", "Self", "Other", "Both")
GROUPS = (("mixed", "Independent", ORANGE, "o"), ("siblings", "Siblings", TEAL, "D"))


def plot(root):
    data = load(root / "evaluation" / "summary.json")
    fig, (a, b, c) = panels(
        "What changes when an individual can sense its own releases?",
        (
            "Neighbor after opening both paths",
            "Private sensing during evolution",
            "Exposed body at home",
        ),
        width=15.2,
        space=0.36,
        bottom=0.25,
        height=5.3,
    )
    for ax in (a, c):
        ax.axhline(0.5, ls="--", lw=1, c=GRAY)
        ax.set(
            xticks=range(4),
            xticklabels=LABELS,
            xlabel="Paths available during evolution",
            ylabel="Beneficial intake",
            ylim=(0.30, 1.04),
        )
    b.axhline(0, ls="--", lw=1, c=GRAY)
    for i, (group, label, color, marker) in enumerate(GROUPS):
        for j, path in enumerate(PATHS):
            home = data["summary"][group][path]["home"]
            for ax, condition, role in (
                (a, "coupled", "neighbor"),
                (c, home, "exposed"),
            ):
                y = np.array(
                    [
                        x
                        for r in data["blocks"]
                        if r["group"] == group and r["paths"] == path
                        for x in r["trials"][condition][role]
                    ]
                )
                x = j + 0.34 * (i - 0.5)
                ax.scatter(
                    x + np.linspace(-0.12, 0.12, len(y)),
                    y,
                    color=color,
                    alpha=0.34,
                    s=7,
                    edgecolors="none",
                    marker=marker,
                )
                ax.scatter(
                    x,
                    y.mean(),
                    s=54,
                    color=color,
                    marker=marker,
                    edgecolors="white",
                    lw=0.7,
                    zorder=3,
                    label=label if j == 0 else None,
                )
    x = data["summary"]["primary"]
    d = np.sort(x["differences"])
    b.bar(np.arange(1, len(d) + 1), d, width=0.93, color=BLUE)
    b.axhline(x["mean"], c=GRAY, lw=1.4)
    b.set(
        xlabel="Matched population index, sorted",
        ylabel="Neighbor gain from self vs neither",
        xticks=[1, len(d) // 2, len(d)],
    )
    finish(
        fig,
        root / "pathways.png",
        "Large symbols show 64-population means. The center panel averages both placements at each index. Positive values favor evolution with access to the individual’s own trace.",
        legend=a,
        columns=1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/channels"))
    plot(p.parse_args().root)
