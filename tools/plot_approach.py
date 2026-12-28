"""Display movement before a second encounter and unaided physical returns."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.figures import BLUE, GRAY, ORANGE, TEAL, dots, finish, panels

LABELS = (
    ("hybrid", "Hybrid", TEAL, "o"),
    ("latent", "Unanchored", BLUE, "s"),
    ("recurrent", "Recurrent", ORANGE, "D"),
)


def plot(data, path):
    rows = data["records"]
    fig, (a, b, c) = panels(
        "What changes after one contact?",
        (
            "Net outcome over a life",
            "Contact on a return visit",
            "First propulsion on return",
        ),
        space=0.32,
    )
    for ax in (a, c):
        ax.axhline(0, ls="--", color=GRAY, lw=0.9)
    for j, (method, label, color, marker) in enumerate(LABELS):
        records = [r for r in rows if r["method"] == method]
        values = [r["cases"]["standard"]["net"] for r in records]
        dots(a, j, values, color, marker, label=label, spread=0.14)
        for i, key in enumerate(("after_gain", "after_harm")):
            probs = [r["probe"]["familiar_8"]["contact"][key] for r in records]
            dots(b, i + 0.19 * (j - 1), probs, color, marker)
            radial = [r["probe"]["familiar_8"]["radial"][key] for r in records]
            dots(c, i + 0.19 * (j - 1), radial, color, marker)
    a.set(
        xticks=[0, 1, 2],
        xticklabels=["Hybrid", "Unanchored", "Recurrent"],
        xlim=(-0.48, 2.48),
        ylabel="Gains − injuries − movement costs",
    )
    a.margins(y=0.15)
    for ax in (b, c):
        ax.set(
            xticks=[0, 1], xticklabels=["After gain", "After injury"], xlim=(-0.5, 1.5)
        )
    b.set(ylim=(-0.07, 1.07), ylabel="Probability of contact within 14 ticks")
    c.set(
        ylim=(-1.08, 1.08),
        ylabel="Toward (+) or away (−) from surface",
        yticks=np.linspace(-1, 1, 5),
    )
    count = len({r["seed"] for r in rows})
    finish(
        fig,
        path,
        f"Open points show {count} training runs per method. Filled symbols show means. "
        f"Each fit uses {data['worlds']:,} test worlds per case. The return follows eight blank ticks.",
        legend=a,
        columns=3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/navigation/evaluation"))
    p.add_argument("--out", type=Path, default=Path("results/navigation/approach.png"))
    args = p.parse_args()
    plot(json.loads((args.root / "summary.json").read_text()), args.out)
