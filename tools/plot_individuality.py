"""Compare paired private skills and recurrence with unfamiliar partners."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels


def behavior(root):
    contexts = []
    for path in sorted(root.glob("context-*-carry.json.gz")):
        data = load(path)
        index = data["settings"]["study"]["quantities"].index("take")
        x = np.array(data["results"]["focal"])[-1, :, :, index]
        contexts.append((x - x.mean(1, keepdims=True)).ravel())
    if len(contexts) != 2:
        raise ValueError("Two independent contexts required")
    return contexts


def plot(root):
    s = load(root / "summary.json")
    fig, (a, b, c) = panels(
        "A habit followed individuals to new neighbors",
        (
            "Matching the two skills",
            "The same 1,536 individuals",
            "Does the difference persist?",
        ),
        width=15.7,
        height=5.45,
        bottom=0.258,
        space=0.36,
        left=0.056,
    )
    gap = np.array(s["pairings"]["focal"]["net"]["effect"]["differences"]) * 1000
    a.hist(gap, bins=25, color=BLUE, alpha=0.8)
    a.axvline(0, color=GRAY, lw=1.5)
    a.axvline(gap.mean(), color=BLUE, lw=2, ls="--")
    a.set(ylabel="Source worlds", xlabel="Own minus swapped pump × 1,000")
    a.text(
        0.97,
        0.945,
        f"Mean {gap.mean():+.3f}",
        color=BLUE,
        ha="right",
        va="top",
        transform=a.transAxes,
    )
    x, y = behavior(root)
    b.scatter(x, y, alpha=0.28, s=11, c=TEAL, lw=0)
    b.axhline(0, color=GRAY, lw=1)
    b.axvline(0, color=GRAY, lw=1)
    b.set(
        xlabel="Withdrawal rate in context A",
        ylabel="Withdrawal rate in context B",
        xlim=(-0.75, 1),
        ylim=(-0.75, 1),
    )
    t = np.arange(1, 5) * 128
    c.axhline(0, color=GRAY, lw=1)
    for metric, mode, color, label in (
        ("take", "carry", TEAL, "Attempts"),
        ("take_hit", "carry", BLUE, "Successes"),
        ("net", "carry", ORANGE, "Net energy"),
        ("take", "erase", GRAY, "Attempts after erasure"),
    ):
        r = [v[mode]["r"] for v in s["continued"][metric]]
        c.plot(
            t,
            r,
            ls="--" if mode == "erase" else "-",
            lw=2,
            marker="o",
            ms=4,
            c=color,
            label=label,
        )
    c.set(
        xticks=t,
        xlabel="End of 128-tick window",
        ylabel="Cross-context correlation",
        ylim=(-0.13, 1),
    )
    finish(
        fig,
        root / "persistence.png",
        "Left shows the focal energy gain per tick for all 256 source groups. Middle uses the final window. Rates and correlations remove each source group’s mean in each context.",
        legend=c,
        columns=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/individuality"))
    plot(parser.parse_args().root)
