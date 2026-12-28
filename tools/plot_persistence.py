"""Timing and persistence of external feedback after environmental exchanges."""

import argparse
from pathlib import Path

import numpy as np

from alife.experiments.archive import load
from tools.figures import BLUE, GRAY, ORANGE, TEAL, finish, panels

GROUPS = (
    ("mixed", "Independent parents", TEAL, "o"),
    ("siblings", "Same parent", ORANGE, "D"),
)


def plot(root):
    data = load(root / "fresh" / "summary.json")
    stats = data["summary"]
    t = data["times"]
    fig, (a, b, c) = panels(
        "Can an older deposit change the next choice?",
        (
            "Exchange deposits once",
            "Loss by population",
            "Change persistence throughout life",
        ),
        height=5.4,
        width=14.4,
        space=0.36,
        bottom=0.27,
    )
    a.axhline(0, c=GRAY, lw=0.9)
    b.axhline(0, c=GRAY, lw=0.9)
    c.axhline(0.5, c=GRAY, lw=0.9, ls="--")
    ids = np.arange(1, len(stats["matched"]["differences"]) + 1)
    order = np.argsort(stats["matched"]["differences"])
    for j, (k, label, color, m) in enumerate(GROUPS):
        d = stats[k]
        normal = np.array(d["exchanges"]["intact"])
        for key, ls in (("older", "-"), ("recent", "--")):
            a.plot(
                t,
                normal - d["exchanges"][key],
                color=color,
                marker=m,
                ms=5,
                lw=2,
                ls=ls,
                label=label if key == "older" else None,
            )
        diff = np.array(d["estimate"]["differences"])[order]
        b.scatter(ids, diff, c=color, s=15, marker=m, edgecolors="none", alpha=0.58)
        values = [
            normal[0],
            *[d["controls"][v] for v in ("one_step", "rescaled", "suppressed")],
        ]
        c.plot(
            np.arange(len(values)) + (j - 0.5) * 0.07,
            values,
            marker=m,
            ms=6,
            lw=2,
            c=color,
        )
    b.plot(ids, np.array(stats["matched"]["differences"])[order], color=BLUE, lw=1.5)
    a.set(xticks=t, xlabel="Tick of the exchange", ylabel="Loss in beneficial intake")
    b.set(
        xticks=[1, len(ids) // 2, len(ids)],
        xlabel="Paired indices sorted by mean loss",
        ylabel="Loss from older deposits",
    )
    c.set(
        xticks=range(4),
        xticklabels=["Normal", "One\nstep", "One step\nrescaled", "Absent"],
        ylabel="Beneficial intake",
        ylim=(0.43, 0.95),
    )
    c.tick_params(axis="x", labelsize=9.5)
    finish(
        fig,
        root / "deposits.png",
        "Solid lines at left exchange older deposits. Dashed lines exchange the newest deposit. The center line averages both placements over ticks 3–6. Dashed at right marks chance.",
        legend=a,
        columns=1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/persistence"))
    plot(p.parse_args().root)
